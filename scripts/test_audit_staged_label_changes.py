#!/usr/bin/env python3
"""test_audit_staged_label_changes.py - Comprehensive tests for audit_staged_label_changes.

Validates all governance requirements, schema constraints, geometric tolerances,
hash checks, collision refusal, deterministic sorting, and input immutability.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure scripts directory is on sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_staged_label_changes import (
    CLASS_MAP,
    audit_staged_label_changes,
    compute_mapped_boxes_sha256,
    compute_sha256,
    is_hex_sha256,
    is_safe_id,
    main,
)


def compute_str_sha256(text: str) -> str:
    """Compute lowercase SHA-256 of utf-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest().lower()


def compute_bytes_sha256(data: bytes) -> str:
    """Compute lowercase SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest().lower()


class TestAuditStagedLabelChanges(unittest.TestCase):
    """Test suite for audit_staged_label_changes CLI and library function."""

    def setUp(self) -> None:
        self.temp_dir_obj = tempfile.TemporaryDirectory()
        self.test_dir = Path(self.temp_dir_obj.name).resolve()

    def tearDown(self) -> None:
        self.temp_dir_obj.cleanup()

    def create_minimal_fixture(
        self,
        rec_id: str = "record_001",
        label_text: str = "0 0.500000 0.500000 0.200000 0.200000\n",
        source_count: int = 1,
        staged_count: int = 1,
        added_heads: int = 0,
        duplicates_removed: int = 0,
        class_changes: int = 0,
        staged_boxes: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, Any], Path]:
        """Create a valid minimal staging record fixture on disk."""
        label_file = self.test_dir / f"{rec_id}_staged.txt"
        label_file.write_text(label_text, encoding="utf-8")
        staged_sha = compute_sha256(label_file)

        if staged_boxes is None:
            if staged_count == 0:
                staged_boxes = []
            else:
                staged_boxes = [
                    {
                        "class_id": 0,
                        "name": "hat",
                        "bbox": [0.5, 0.5, 0.2, 0.2],
                    }
                ]

        rec: Dict[str, Any] = {
            "id": rec_id,
            "source_image_sha256": "a" * 64,
            "source_label_sha256": "b" * 64,
            "source_mapped_boxes_sha256": "c" * 64,
            "staged_label": str(label_file),
            "staged_label_sha256": staged_sha,
            "source_boxes_count": source_count,
            "staged_boxes_count": staged_count,
            "staged_boxes": staged_boxes,
            "changes": {
                "added_heads": added_heads,
                "duplicates_removed": duplicates_removed,
                "class_changes": class_changes,
            },
            "accepted": False,
            "imported": False,
            "project_split": None,
        }
        return rec, label_file

    def test_valid_minimal(self) -> None:
        """Test minimal valid manifest without optional source paths."""
        rec, _ = self.create_minimal_fixture()
        manifest_file = self.test_dir / "manifest.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "audit_report.json"

        report = audit_staged_label_changes(
            manifest_path=manifest_file, output_path=output_file
        )

        self.assertTrue(output_file.is_file())
        self.assertEqual(report["status"], "STAGED_LABEL_AUDIT_ONLY")
        self.assertEqual(report["accepted"], 0)
        self.assertEqual(report["imported"], 0)
        self.assertEqual(report["splits_assigned"], 0)
        self.assertFalse(report["source_file_hashes_verified"])
        self.assertEqual(report["totals"]["records"], 1)
        self.assertEqual(report["totals"]["source_boxes"], 1)
        self.assertEqual(report["totals"]["staged_boxes"], 1)
        self.assertEqual(report["totals"]["added_heads"], 0)
        self.assertEqual(report["totals"]["duplicates_removed"], 0)
        self.assertEqual(report["totals"]["class_changes"], 0)
        self.assertEqual(report["totals"]["source_file_hashes_verified_count"], 0)
        self.assertFalse(report["totals"]["source_file_hashes_verified"])

        rec_out = report["records"][0]
        self.assertEqual(rec_out["id"], "record_001")
        self.assertFalse(rec_out["source_file_hashes_verified"])
        self.assertFalse(rec_out["source_image_verified"])
        self.assertFalse(rec_out["source_label_verified"])
        self.assertFalse(rec_out["accepted"])
        self.assertFalse(rec_out["imported"])
        self.assertIsNone(rec_out["project_split"])

        # Check provenance
        manifest_sha = compute_sha256(manifest_file)
        self.assertEqual(
            report["input_provenance"]["manifest_sha256"], manifest_sha
        )
        self.assertEqual(
            report["input_provenance"]["manifest_path"], str(manifest_file.resolve())
        )

    def test_valid_with_source_paths(self) -> None:
        """Test valid manifest with both optional source_image and source_label."""
        # Create source image (dummy binary data)
        src_img_file = self.test_dir / "source.jpg"
        dummy_img_bytes = b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        src_img_file.write_bytes(dummy_img_bytes)
        src_img_sha = compute_sha256(src_img_file)

        # Create source label (2 boxes)
        src_lbl_file = self.test_dir / "source.txt"
        src_lbl_content = (
            "0 0.100000 0.100000 0.100000 0.100000\n"
            "1 0.600000 0.600000 0.300000 0.300000\n"
        )
        src_lbl_file.write_text(src_lbl_content, encoding="utf-8")
        src_lbl_sha = compute_sha256(src_lbl_file)

        # Create staged label (2 boxes: 1 class changed from 0 to 1)
        staged_lbl_file = self.test_dir / "staged.txt"
        staged_lbl_content = (
            "1 0.100000 0.100000 0.100000 0.100000\n"
            "1 0.600000 0.600000 0.300000 0.300000\n"
        )
        staged_lbl_file.write_text(staged_lbl_content, encoding="utf-8")
        staged_lbl_sha = compute_sha256(staged_lbl_file)

        staged_boxes = [
            {"class_id": 1, "name": "person", "bbox": [0.1, 0.1, 0.1, 0.1]},
            {"class_id": 1, "name": "person", "bbox": [0.6, 0.6, 0.3, 0.3]},
        ]

        rec: Dict[str, Any] = {
            "id": "rec_full_provenance",
            "source_image": str(src_img_file),
            "source_image_sha256": src_img_sha,
            "source_label": str(src_lbl_file),
            "source_label_sha256": src_lbl_sha,
            "source_mapped_boxes_sha256": "f" * 64,
            "staged_label": str(staged_lbl_file),
            "staged_label_sha256": staged_lbl_sha,
            "source_boxes_count": 2,
            "staged_boxes_count": 2,
            "staged_boxes": staged_boxes,
            "changes": {
                "added_heads": 0,
                "duplicates_removed": 0,
                "class_changes": 1,
            },
            "accepted": False,
            "imported": False,
            "project_split": None,
        }

        manifest_file = self.test_dir / "manifest.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "audit_report.json"

        report = audit_staged_label_changes(manifest_file, output_file)

        self.assertTrue(output_file.is_file())
        self.assertTrue(report["source_file_hashes_verified"])
        self.assertTrue(report["totals"]["source_file_hashes_verified"])
        self.assertEqual(report["totals"]["source_file_hashes_verified_count"], 1)

        rec_out = report["records"][0]
        self.assertTrue(rec_out["source_file_hashes_verified"])
        self.assertTrue(rec_out["source_image_verified"])
        self.assertTrue(rec_out["source_label_verified"])
        self.assertEqual(rec_out["changes"]["class_changes"], 1)

    def test_empty_label_allowed_only_when_zero_count(self) -> None:
        """Test that empty staged labels are allowed if and only if staged_boxes_count is zero."""
        empty_lbl_file = self.test_dir / "empty_staged.txt"
        empty_lbl_file.write_text("", encoding="utf-8")
        empty_sha = compute_sha256(empty_lbl_file)

        # 1. Valid: count is 0 and label is empty
        rec_zero: Dict[str, Any] = {
            "id": "rec_zero",
            "source_image_sha256": "1" * 64,
            "source_label_sha256": "2" * 64,
            "source_mapped_boxes_sha256": "3" * 64,
            "staged_label": str(empty_lbl_file),
            "staged_label_sha256": empty_sha,
            "source_boxes_count": 1,
            "staged_boxes_count": 0,
            "staged_boxes": [],
            "changes": {
                "added_heads": 0,
                "duplicates_removed": 1,
                "class_changes": 0,
            },
            "accepted": False,
            "imported": False,
            "project_split": None,
        }

        manifest_file = self.test_dir / "manifest_zero.json"
        manifest_file.write_text(json.dumps([rec_zero]), encoding="utf-8")
        output_file = self.test_dir / "report_zero.json"

        report = audit_staged_label_changes(manifest_file, output_file)
        self.assertTrue(output_file.is_file())
        self.assertEqual(report["totals"]["staged_boxes"], 0)

        # 2. Invalid: staged_boxes_count is 1 but label is empty
        rec_invalid = copy.deepcopy(rec_zero)
        rec_invalid["id"] = "rec_invalid_empty"
        rec_invalid["staged_boxes_count"] = 1
        rec_invalid["changes"]["duplicates_removed"] = 0
        rec_invalid["staged_boxes"] = [
            {"class_id": 0, "name": "hat", "bbox": [0.5, 0.5, 0.2, 0.2]}
        ]

        manifest_invalid = self.test_dir / "manifest_invalid.json"
        manifest_invalid.write_text(json.dumps([rec_invalid]), encoding="utf-8")
        output_invalid = self.test_dir / "report_invalid.json"

        with self.assertRaises(ValueError):
            audit_staged_label_changes(manifest_invalid, output_invalid)
        self.assertFalse(output_invalid.exists())

        # 3. Invalid: staged_boxes_count is 0 but label has rows
        nonempty_file = self.test_dir / "nonempty.txt"
        nonempty_file.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        rec_nonzero_label = copy.deepcopy(rec_zero)
        rec_nonzero_label["id"] = "rec_nonzero_label"
        rec_nonzero_label["staged_label"] = str(nonempty_file)
        rec_nonzero_label["staged_label_sha256"] = compute_sha256(nonempty_file)

        manifest_nz = self.test_dir / "manifest_nz.json"
        manifest_nz.write_text(json.dumps([rec_nonzero_label]), encoding="utf-8")
        output_nz = self.test_dir / "report_nz.json"

        with self.assertRaises(ValueError):
            audit_staged_label_changes(manifest_nz, output_nz)
        self.assertFalse(output_nz.exists())

    def test_staged_hash_mismatch(self) -> None:
        """Test rejection when staged_label hash does not match staged_label_sha256."""
        rec, _ = self.create_minimal_fixture()
        rec["staged_label_sha256"] = "9" * 64

        manifest_file = self.test_dir / "manifest_bad_hash.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "output.json"

        with self.assertRaises(ValueError) as ctx:
            audit_staged_label_changes(manifest_file, output_file)
        self.assertIn("staged_label SHA-256 mismatch", str(ctx.exception))
        self.assertFalse(output_file.exists())

    def test_source_hash_mismatch(self) -> None:
        """Test rejection on source_image or source_label hash mismatch."""
        # 1. source_image hash mismatch
        src_img = self.test_dir / "img.png"
        src_img.write_bytes(b"dummy image bytes")
        rec, _ = self.create_minimal_fixture()
        rec["source_image"] = str(src_img)
        rec["source_image_sha256"] = "8" * 64  # mismatch

        manifest_img = self.test_dir / "manifest_img_mismatch.json"
        manifest_img.write_text(json.dumps([rec]), encoding="utf-8")
        output_img = self.test_dir / "output_img.json"

        with self.assertRaises(ValueError) as ctx:
            audit_staged_label_changes(manifest_img, output_img)
        self.assertIn("source_image SHA-256 mismatch", str(ctx.exception))
        self.assertFalse(output_img.exists())

        # 2. source_label hash mismatch
        src_lbl = self.test_dir / "src_lbl.txt"
        src_lbl.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        rec["source_image"] = None
        rec["source_image_sha256"] = "a" * 64
        rec["source_label"] = str(src_lbl)
        rec["source_label_sha256"] = "7" * 64  # mismatch

        manifest_lbl = self.test_dir / "manifest_lbl_mismatch.json"
        manifest_lbl.write_text(json.dumps([rec]), encoding="utf-8")
        output_lbl = self.test_dir / "output_lbl.json"

        with self.assertRaises(ValueError) as ctx:
            audit_staged_label_changes(manifest_lbl, output_lbl)
        self.assertIn("source_label SHA-256 mismatch", str(ctx.exception))
        self.assertFalse(output_lbl.exists())

        # 3. source_label row count mismatch
        staged_5_file = self.test_dir / "staged_5_rows.txt"
        staged_5_file.write_text(
            "0 0.1 0.1 0.05 0.05\n"
            "0 0.2 0.2 0.05 0.05\n"
            "0 0.3 0.3 0.05 0.05\n"
            "0 0.4 0.4 0.05 0.05\n"
            "0 0.5 0.5 0.05 0.05\n",
            encoding="utf-8",
        )
        rec["staged_label"] = str(staged_5_file)
        rec["staged_label_sha256"] = compute_sha256(staged_5_file)
        rec["staged_boxes"] = [
            {"class_id": 0, "name": "hat", "bbox": [0.1, 0.1, 0.05, 0.05]},
            {"class_id": 0, "name": "hat", "bbox": [0.2, 0.2, 0.05, 0.05]},
            {"class_id": 0, "name": "hat", "bbox": [0.3, 0.3, 0.05, 0.05]},
            {"class_id": 0, "name": "hat", "bbox": [0.4, 0.4, 0.05, 0.05]},
            {"class_id": 0, "name": "hat", "bbox": [0.5, 0.5, 0.05, 0.05]},
        ]
        rec["source_label_sha256"] = compute_sha256(src_lbl)
        rec["source_boxes_count"] = 5  # File only has 1 line!
        rec["staged_boxes_count"] = 5
        rec["changes"]["added_heads"] = 0
        rec["changes"]["duplicates_removed"] = 0

        manifest_count = self.test_dir / "manifest_src_count.json"
        manifest_count.write_text(json.dumps([rec]), encoding="utf-8")
        output_count = self.test_dir / "output_count.json"

        with self.assertRaises(ValueError) as ctx:
            audit_staged_label_changes(manifest_count, output_count)
        self.assertIn("source_label row count", str(ctx.exception))
        self.assertFalse(output_count.exists())

    def test_malformed_row(self) -> None:
        """Test rejection when YOLO label contains malformed rows (field count != 5 or non-numeric)."""
        malformed_cases = [
            "0 0.5 0.5 0.2\n",                      # 4 fields
            "0 0.5 0.5 0.2 0.2 0.9\n",              # 6 fields
            "0 0.5 0.5 bad_coord 0.2\n",            # non-numeric coordinate
            "foo 0.5 0.5 0.2 0.2\n",                # non-numeric class
        ]

        for idx, bad_text in enumerate(malformed_cases):
            lbl_file = self.test_dir / f"bad_row_{idx}.txt"
            lbl_file.write_text(bad_text, encoding="utf-8")
            lbl_sha = compute_sha256(lbl_file)

            rec, _ = self.create_minimal_fixture(rec_id=f"rec_bad_row_{idx}")
            rec["staged_label"] = str(lbl_file)
            rec["staged_label_sha256"] = lbl_sha

            manifest_file = self.test_dir / f"manifest_bad_row_{idx}.json"
            manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
            output_file = self.test_dir / f"output_bad_row_{idx}.json"

            with self.assertRaises(ValueError):
                audit_staged_label_changes(manifest_file, output_file)
            self.assertFalse(output_file.exists())

    def test_invalid_class(self) -> None:
        """Test rejection when class is not integral 0 or 1."""
        invalid_classes = ["2", "-1", "0.5", "1.5"]
        for idx, bad_cls in enumerate(invalid_classes):
            lbl_file = self.test_dir / f"bad_cls_{idx}.txt"
            lbl_file.write_text(f"{bad_cls} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            lbl_sha = compute_sha256(lbl_file)

            rec, _ = self.create_minimal_fixture(rec_id=f"rec_bad_cls_{idx}")
            rec["staged_label"] = str(lbl_file)
            rec["staged_label_sha256"] = lbl_sha

            manifest_file = self.test_dir / f"manifest_bad_cls_{idx}.json"
            manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
            output_file = self.test_dir / f"output_bad_cls_{idx}.json"

            with self.assertRaises(ValueError) as ctx:
                audit_staged_label_changes(manifest_file, output_file)
            self.assertIn("class ID must be integral 0 or 1", str(ctx.exception))
            self.assertFalse(output_file.exists())

    def test_nonfinite_boxes(self) -> None:
        """Test rejection when coordinates are nan or inf in row or staged_boxes."""
        nonfinite_rows = [
            "0 nan 0.5 0.2 0.2\n",
            "0 0.5 inf 0.2 0.2\n",
            "0 0.5 0.5 -inf 0.2\n",
        ]
        for idx, bad_text in enumerate(nonfinite_rows):
            lbl_file = self.test_dir / f"bad_nonfinite_{idx}.txt"
            lbl_file.write_text(bad_text, encoding="utf-8")
            lbl_sha = compute_sha256(lbl_file)

            rec, _ = self.create_minimal_fixture(rec_id=f"rec_bad_nf_{idx}")
            rec["staged_label"] = str(lbl_file)
            rec["staged_label_sha256"] = lbl_sha

            manifest_file = self.test_dir / f"manifest_bad_nf_{idx}.json"
            manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
            output_file = self.test_dir / f"output_bad_nf_{idx}.json"

            with self.assertRaises(ValueError):
                audit_staged_label_changes(manifest_file, output_file)
            self.assertFalse(output_file.exists())

    def test_out_of_range_and_extents_boxes(self) -> None:
        """Test box extents within [0, 1] tolerance 1e-8, and rejection when exceeded."""
        # 1. Non-positive width or height
        for w, h in [(0.0, 0.2), (-0.1, 0.2), (0.2, 0.0), (0.2, -0.05)]:
            lbl_file = self.test_dir / "non_pos.txt"
            lbl_file.write_text(f"0 0.5 0.5 {w} {h}\n", encoding="utf-8")
            rec, _ = self.create_minimal_fixture()
            rec["staged_label"] = str(lbl_file)
            rec["staged_label_sha256"] = compute_sha256(lbl_file)
            rec["staged_boxes"][0]["bbox"] = [0.5, 0.5, w, h]

            manifest_file = self.test_dir / "manifest_nonpos.json"
            manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
            output_file = self.test_dir / "output_nonpos.json"

            with self.assertRaises(ValueError):
                audit_staged_label_changes(manifest_file, output_file)
            self.assertFalse(output_file.exists())

        # 2. Extents exceeding [0, 1] beyond 1e-8 tolerance
        out_of_range_cases = [
            (0.05, 0.5, 0.2, 0.2),   # x1 = -0.05 < -1e-8
            (0.95, 0.5, 0.2, 0.2),   # x2 = 1.05 > 1.0 + 1e-8
            (0.5, 0.05, 0.2, 0.2),   # y1 = -0.05 < -1e-8
            (0.5, 0.95, 0.2, 0.2),   # y2 = 1.05 > 1.0 + 1e-8
            (1.05, 0.5, 0.1, 0.1),   # center cx > 1.0
            (-0.05, 0.5, 0.1, 0.1),  # center cx < 0.0
        ]
        for idx, (cx, cy, bw, bh) in enumerate(out_of_range_cases):
            lbl_file = self.test_dir / f"oor_{idx}.txt"
            lbl_file.write_text(f"0 {cx} {cy} {bw} {bh}\n", encoding="utf-8")
            rec, _ = self.create_minimal_fixture(rec_id=f"rec_oor_{idx}")
            rec["staged_label"] = str(lbl_file)
            rec["staged_label_sha256"] = compute_sha256(lbl_file)
            rec["staged_boxes"][0]["bbox"] = [cx, cy, bw, bh]

            manifest_file = self.test_dir / f"manifest_oor_{idx}.json"
            manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
            output_file = self.test_dir / f"output_oor_{idx}.json"

            with self.assertRaises(ValueError):
                audit_staged_label_changes(manifest_file, output_file)
            self.assertFalse(output_file.exists())

        # 3. Extents at boundary within 1e-8 tolerance must PASS
        # x1 = 0.5 - 0.5 = 0.0, perfectly on boundary
        # y1 = 0.5 - 0.5 = 0.0, y2 = 1.0
        lbl_bound = self.test_dir / "boundary.txt"
        lbl_bound.write_text("0 0.500000000 0.500000000 1.000000000 1.000000000\n", encoding="utf-8")
        rec_bound, _ = self.create_minimal_fixture(rec_id="rec_boundary")
        rec_bound["staged_label"] = str(lbl_bound)
        rec_bound["staged_label_sha256"] = compute_sha256(lbl_bound)
        rec_bound["staged_boxes"][0]["bbox"] = [0.5, 0.5, 1.0, 1.0]

        manifest_bound = self.test_dir / "manifest_bound.json"
        manifest_bound.write_text(json.dumps([rec_bound]), encoding="utf-8")
        output_bound = self.test_dir / "output_bound.json"

        rep = audit_staged_label_changes(manifest_bound, output_bound)
        self.assertTrue(output_bound.exists())
        self.assertEqual(rep["status"], "STAGED_LABEL_AUDIT_ONLY")

    def test_row_vs_staged_boxes_mismatch(self) -> None:
        """Test strict validation between parsed YOLO rows and staged_boxes array."""
        # 1. Class ID mismatch
        rec, _ = self.create_minimal_fixture()
        rec["staged_boxes"][0]["class_id"] = 1
        rec["staged_boxes"][0]["name"] = "person"

        manifest_file = self.test_dir / "manifest_cls_mismatch.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "output_cls_mismatch.json"

        with self.assertRaises(ValueError) as ctx:
            audit_staged_label_changes(manifest_file, output_file)
        self.assertIn("class_id mismatch", str(ctx.exception))
        self.assertFalse(output_file.exists())

        # 2. Name mismatch for class_id
        rec, _ = self.create_minimal_fixture()
        rec["staged_boxes"][0]["class_id"] = 0
        rec["staged_boxes"][0]["name"] = "person"  # should be "hat"

        manifest_file = self.test_dir / "manifest_name_mismatch.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "output_name_mismatch.json"

        with self.assertRaises(ValueError) as ctx:
            audit_staged_label_changes(manifest_file, output_file)
        self.assertIn("does not match class_id", str(ctx.exception))
        self.assertFalse(output_file.exists())

        # 3. Coordinate mismatch > 1e-8
        rec, _ = self.create_minimal_fixture()
        rec["staged_boxes"][0]["bbox"] = [0.5001, 0.5, 0.2, 0.2]  # diff = 0.0001 > 1e-8

        manifest_file = self.test_dir / "manifest_coord_mismatch.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "output_coord_mismatch.json"

        with self.assertRaises(ValueError) as ctx:
            audit_staged_label_changes(manifest_file, output_file)
        self.assertIn("coordinates mismatch", str(ctx.exception))
        self.assertFalse(output_file.exists())

        # 4. Coordinate match within 1e-8 tolerance PASSES
        rec, _ = self.create_minimal_fixture()
        rec["staged_boxes"][0]["bbox"] = [0.5 + 1e-9, 0.5 - 1e-9, 0.2, 0.2]

        manifest_file = self.test_dir / "manifest_coord_tol.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "output_coord_tol.json"

        rep = audit_staged_label_changes(manifest_file, output_file)
        self.assertTrue(output_file.exists())

    def test_invalid_counts_and_arithmetic(self) -> None:
        """Test validation of count nonnegativity, arithmetic, and class_changes constraint."""
        # 1. Arithmetic mismatch: 1 + 1 - 0 = 2 != 1
        rec, _ = self.create_minimal_fixture()
        rec["changes"]["added_heads"] = 1  # 1 + 1 - 0 = 2 != staged_count 1

        manifest_file = self.test_dir / "manifest_arith.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "output_arith.json"

        with self.assertRaises(ValueError) as ctx:
            audit_staged_label_changes(manifest_file, output_file)
        self.assertIn("count arithmetic mismatch", str(ctx.exception))
        self.assertFalse(output_file.exists())

        # 2. class_changes exceeds min(source_count, staged_count)
        rec, _ = self.create_minimal_fixture()
        rec["changes"]["class_changes"] = 5  # min is 1

        manifest_file = self.test_dir / "manifest_cc.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "output_cc.json"

        with self.assertRaises(ValueError) as ctx:
            audit_staged_label_changes(manifest_file, output_file)
        self.assertIn("class_changes", str(ctx.exception))
        self.assertFalse(output_file.exists())

        # 3. Negative count
        rec, _ = self.create_minimal_fixture()
        rec["source_boxes_count"] = -1

        manifest_file = self.test_dir / "manifest_neg.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "output_neg.json"

        with self.assertRaises(ValueError):
            audit_staged_label_changes(manifest_file, output_file)
        self.assertFalse(output_file.exists())

        # 4. Boolean passed where integer required
        rec, _ = self.create_minimal_fixture()
        rec["source_boxes_count"] = True  # bool is int subclass in Python

        manifest_file = self.test_dir / "manifest_bool_count.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "output_bool_count.json"

        with self.assertRaises(ValueError):
            audit_staged_label_changes(manifest_file, output_file)
        self.assertFalse(output_file.exists())

    def test_accepted_imported_split_rejection(self) -> None:
        """Test strict rejection of non-false accepted/imported and non-null split."""
        bad_flags = [
            ("accepted", True),
            ("accepted", 0),
            ("accepted", "false"),
            ("accepted", None),
            ("imported", True),
            ("imported", 0),
            ("imported", "false"),
            ("imported", None),
            ("project_split", "train"),
            ("project_split", "val"),
            ("project_split", ""),
            ("project_split", 0),
        ]

        for field, bad_val in bad_flags:
            rec, _ = self.create_minimal_fixture()
            rec[field] = bad_val

            manifest_file = self.test_dir / f"manifest_{field}_{type(bad_val).__name__}.json"
            manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
            output_file = self.test_dir / f"output_{field}_{type(bad_val).__name__}.json"

            with self.assertRaises(ValueError):
                audit_staged_label_changes(manifest_file, output_file)
            self.assertFalse(output_file.exists())

    def test_duplicate_id(self) -> None:
        """Test rejection when duplicate IDs exist in staging manifest."""
        rec1, _ = self.create_minimal_fixture(rec_id="rec_dup")
        rec2, _ = self.create_minimal_fixture(rec_id="rec_dup")

        manifest_file = self.test_dir / "manifest_dup.json"
        manifest_file.write_text(json.dumps([rec1, rec2]), encoding="utf-8")
        output_file = self.test_dir / "output_dup.json"

        with self.assertRaises(ValueError) as ctx:
            audit_staged_label_changes(manifest_file, output_file)
        self.assertIn("Duplicate record id", str(ctx.exception))
        self.assertFalse(output_file.exists())

    def test_unsafe_id(self) -> None:
        """Test rejection of path traversal and forbidden characters in record ID."""
        unsafe_ids = [
            "../secret",
            "..",
            ".",
            "path/to/something",
            "path\\to\\something",
            "id:colon",
            "id*star",
            "id?question",
            'id"quote',
            "id<angle",
            "id>angle",
            "id|pipe",
            " id_with_space_at_start",
            "id_with_space_at_end ",
            "",
        ]
        for idx, uid in enumerate(unsafe_ids):
            rec, _ = self.create_minimal_fixture()
            rec["id"] = uid

            manifest_file = self.test_dir / f"manifest_uid_{idx}.json"
            manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
            output_file = self.test_dir / f"output_uid_{idx}.json"

            with self.assertRaises(ValueError):
                audit_staged_label_changes(manifest_file, output_file)
            self.assertFalse(output_file.exists())

    def test_missing_fields(self) -> None:
        """Test rejection when required fields are missing from record, changes, or staged_boxes."""
        req_fields = [
            "id",
            "source_image_sha256",
            "source_label_sha256",
            "source_mapped_boxes_sha256",
            "staged_label",
            "staged_label_sha256",
            "source_boxes_count",
            "staged_boxes_count",
            "staged_boxes",
            "changes",
            "accepted",
            "imported",
            "project_split",
        ]

        for field in req_fields:
            rec, _ = self.create_minimal_fixture(rec_id=f"rec_miss_{field}")
            del rec[field]

            manifest_file = self.test_dir / f"manifest_miss_{field}.json"
            manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
            output_file = self.test_dir / f"output_miss_{field}.json"

            with self.assertRaises(ValueError):
                audit_staged_label_changes(manifest_file, output_file)
            self.assertFalse(output_file.exists())

        # Missing field inside changes
        for ch_sub in ("added_heads", "duplicates_removed", "class_changes"):
            rec, _ = self.create_minimal_fixture(rec_id=f"rec_miss_ch_{ch_sub}")
            del rec["changes"][ch_sub]

            manifest_file = self.test_dir / f"manifest_miss_ch_{ch_sub}.json"
            manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
            output_file = self.test_dir / f"output_miss_ch_{ch_sub}.json"

            with self.assertRaises(ValueError):
                audit_staged_label_changes(manifest_file, output_file)
            self.assertFalse(output_file.exists())

        # Missing field inside staged_boxes[0]
        for sb_sub in ("class_id", "name", "bbox"):
            rec, _ = self.create_minimal_fixture(rec_id=f"rec_miss_sb_{sb_sub}")
            del rec["staged_boxes"][0][sb_sub]

            manifest_file = self.test_dir / f"manifest_miss_sb_{sb_sub}.json"
            manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
            output_file = self.test_dir / f"output_miss_sb_{sb_sub}.json"

            with self.assertRaises(ValueError):
                audit_staged_label_changes(manifest_file, output_file)
            self.assertFalse(output_file.exists())

    def test_output_collision(self) -> None:
        """Test refusal to overwrite pre-existing output file."""
        rec, _ = self.create_minimal_fixture()
        manifest_file = self.test_dir / "manifest.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")

        output_file = self.test_dir / "existing_output.json"
        original_content = "PRE-EXISTING CONTENT NEVER OVERWRITE"
        output_file.write_text(original_content, encoding="utf-8")

        with self.assertRaises(FileExistsError):
            audit_staged_label_changes(manifest_file, output_file)

        # Confirm content was untouched
        self.assertEqual(output_file.read_text(encoding="utf-8"), original_content)

    def test_deterministic_record_order(self) -> None:
        """Test output records are deterministically sorted by id regardless of input order."""
        rec_c, _ = self.create_minimal_fixture(rec_id="rec_charlie")
        rec_a, _ = self.create_minimal_fixture(rec_id="rec_alpha")
        rec_b, _ = self.create_minimal_fixture(rec_id="rec_bravo")

        manifest_file = self.test_dir / "manifest_unsorted.json"
        # Input order: Charlie, Alpha, Bravo
        manifest_file.write_text(json.dumps([rec_c, rec_a, rec_b]), encoding="utf-8")
        output_file = self.test_dir / "output_sorted.json"

        report = audit_staged_label_changes(manifest_file, output_file)

        output_ids = [r["id"] for r in report["records"]]
        self.assertEqual(output_ids, ["rec_alpha", "rec_bravo", "rec_charlie"])

    def test_source_immutability(self) -> None:
        """Test that input manifest and referenced files remain completely unchanged."""
        src_img = self.test_dir / "orig_image.bin"
        src_img.write_bytes(b"\x00\x01\x02\x03\x04" * 100)
        img_sha_pre = compute_sha256(src_img)

        src_lbl = self.test_dir / "orig_label.txt"
        src_lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        lbl_sha_pre = compute_sha256(src_lbl)

        stg_lbl = self.test_dir / "orig_staged.txt"
        stg_lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        stg_sha_pre = compute_sha256(stg_lbl)

        rec: Dict[str, Any] = {
            "id": "rec_immutability_check",
            "source_image": str(src_img),
            "source_image_sha256": img_sha_pre,
            "source_label": str(src_lbl),
            "source_label_sha256": lbl_sha_pre,
            "source_mapped_boxes_sha256": "e" * 64,
            "staged_label": str(stg_lbl),
            "staged_label_sha256": stg_sha_pre,
            "source_boxes_count": 1,
            "staged_boxes_count": 1,
            "staged_boxes": [{"class_id": 0, "name": "hat", "bbox": [0.5, 0.5, 0.2, 0.2]}],
            "changes": {"added_heads": 0, "duplicates_removed": 0, "class_changes": 0},
            "accepted": False,
            "imported": False,
            "project_split": None,
        }

        manifest_file = self.test_dir / "manifest_immutable.json"
        manifest_file.write_text(json.dumps([rec], indent=2), encoding="utf-8")
        manifest_sha_pre = compute_sha256(manifest_file)

        output_file = self.test_dir / "output_immutable.json"
        audit_staged_label_changes(manifest_file, output_file)

        # Verify all input checksums are exactly identical after execution
        self.assertEqual(compute_sha256(src_img), img_sha_pre)
        self.assertEqual(compute_sha256(src_lbl), lbl_sha_pre)
        self.assertEqual(compute_sha256(stg_lbl), stg_sha_pre)
        self.assertEqual(compute_sha256(manifest_file), manifest_sha_pre)

    def test_no_output_on_invalid_input(self) -> None:
        """Verify that any failure prevents creation of the output report file."""
        rec, _ = self.create_minimal_fixture()
        rec["accepted"] = True  # deliberate failure

        manifest_file = self.test_dir / "manifest_fail.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "never_created.json"

        # Via library call
        with self.assertRaises(ValueError):
            audit_staged_label_changes(manifest_file, output_file)
        self.assertFalse(output_file.exists())

        # Via CLI main()
        exit_code = main(["--manifest", str(manifest_file), "--output", str(output_file)])
        self.assertEqual(exit_code, 1)
        self.assertFalse(output_file.exists())

    def test_cli_execution_success(self) -> None:
        """Test CLI main() execution succeeds and returns 0 on valid input."""
        rec, _ = self.create_minimal_fixture()
        manifest_file = self.test_dir / "manifest_cli.json"
        manifest_file.write_text(json.dumps([rec]), encoding="utf-8")
        output_file = self.test_dir / "output_cli.json"

        exit_code = main(["--manifest", str(manifest_file), "--output", str(output_file)])
        self.assertEqual(exit_code, 0)
        self.assertTrue(output_file.is_file())

        with open(output_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["status"], "STAGED_LABEL_AUDIT_ONLY")

    def test_jsonl_manifest_support(self) -> None:
        """Test that manifest formatted as JSONL is accepted."""
        rec1, _ = self.create_minimal_fixture(rec_id="rec_jsonl_1")
        rec2, _ = self.create_minimal_fixture(rec_id="rec_jsonl_2")

        manifest_file = self.test_dir / "manifest.jsonl"
        manifest_file.write_text(
            json.dumps(rec1) + "\n" + json.dumps(rec2) + "\n",
            encoding="utf-8",
        )
        output_file = self.test_dir / "output_jsonl.json"

        report = audit_staged_label_changes(manifest_file, output_file)
        self.assertEqual(report["totals"]["records"], 2)


if __name__ == "__main__":
    unittest.main()
