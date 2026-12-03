#!/usr/bin/env python3
"""test_render_curation_review.py - Comprehensive tests for review-packet renderer.

Tests only with temporary synthetic images and labels.
Verifies fail-closed input validation, correct geometry and hashes, safe IDs,
rejection of directories/symlinks, overwrite prevention, and absence of side-effects.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

spec = importlib.util.spec_from_file_location(
    "renderer", Path(__file__).with_name("render_curation_review.py")
)
if spec is None or spec.loader is None:
    raise ImportError("Could not load render_curation_review.py")
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


class RenderCurationReviewTests(unittest.TestCase):
    """Unit tests for review packet rendering and validation."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

        # Create synthetic fixture image (200x150)
        self.img_w = 200
        self.img_h = 150
        self.synth_img_path = self.root / "sample_img.png"
        img = Image.new("RGB", (self.img_w, self.img_h), color=(100, 150, 200))
        img.save(self.synth_img_path, format="PNG")
        self.file_sha256 = renderer.compute_sha256(self.synth_img_path)

        # Create synthetic fixture label
        self.synth_label_path = self.root / "sample_lbl.txt"
        self.synth_label_path.write_text("0 0.4 0.4 0.2 0.2\n1 0.5 0.5 0.4 0.6\n", encoding="utf-8")
        self.label_sha256 = renderer.compute_sha256(self.synth_label_path)

        # Mapped boxes:
        # Box 0: hat, bbox: [0.4, 0.4, 0.2, 0.2]
        # Box 1: person, bbox: [0.5, 0.5, 0.4, 0.6]
        self.mapped_boxes: List[Dict[str, Any]] = [
            {"class_id": 0, "name": "hat", "bbox": [0.4, 0.4, 0.2, 0.2]},
            {"class_id": 1, "name": "person", "bbox": [0.5, 0.5, 0.4, 0.6]},
        ]
        self.mapped_boxes_sha256 = renderer.compute_mapped_boxes_sha256(self.mapped_boxes)

        self.valid_record: Dict[str, Any] = {
            "id": "rec_001",
            "resolved_image_path": str(self.synth_img_path),
            "resolved_label_path": str(self.synth_label_path),
            "file_sha256": self.file_sha256,
            "label_sha256": self.label_sha256,
            "width": self.img_w,
            "height": self.img_h,
            "mapped_boxes": copy.deepcopy(self.mapped_boxes),
            "mapped_boxes_sha256": self.mapped_boxes_sha256,
        }

        self.seq = 0

    def create_case(
        self,
        records: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Path, Path, Dict[str, bytes]]:
        """Write synthetic queue file and return (queue_path, output_path, snapshot_of_sources)."""
        self.seq += 1
        case_dir = self.root / f"case_{self.seq}"
        case_dir.mkdir(parents=True, exist_ok=True)
        queue_path = case_dir / "queue.json"

        recs = records if records is not None else [copy.deepcopy(self.valid_record)]
        queue_path.write_text(json.dumps(recs, indent=2), encoding="utf-8")

        output_path = case_dir / "review_output"

        # Record snapshots to verify no mutation
        snapshot = {
            "queue": queue_path.read_bytes(),
            "image": self.synth_img_path.read_bytes(),
            "label": self.synth_label_path.read_bytes(),
        }
        return queue_path, output_path, snapshot

    def assert_sources_unmutated(
        self,
        queue_path: Path,
        snapshot: Dict[str, bytes],
    ) -> None:
        """Verify none of the source files were modified."""
        self.assertEqual(queue_path.read_bytes(), snapshot["queue"])
        self.assertEqual(self.synth_img_path.read_bytes(), snapshot["image"])
        self.assertEqual(self.synth_label_path.read_bytes(), snapshot["label"])

    def test_relative_input_link_checked_before_resolve(self) -> None:
        # Simulate a link without requiring Windows link-creation privileges.
        for field, target in (("resolved_image_path", self.synth_img_path),
                              ("resolved_label_path", self.synth_label_path)):
            rec = copy.deepcopy(self.valid_record)
            rec[field] = "../" + target.name
            queue_path, output_path, snapshot = self.create_case([rec])
            raw_link = queue_path.parent / rec[field]
            original_islink = os.path.islink
            with patch.object(renderer.os.path, "islink",
                              side_effect=lambda p: str(p) == str(raw_link) or original_islink(p)):
                with self.assertRaisesRegex(ValueError, "symlink"):
                    renderer.render_curation_review(queue_path, ["rec_001"], output_path)
            self.assertFalse(output_path.exists())
            self.assert_sources_unmutated(queue_path, snapshot)

    def test_valid_packet_generation(self) -> None:
        """Test valid queue record renders original, overlay, atlas, and manifest."""
        queue_path, output_path, snapshot = self.create_case()

        summary = renderer.render_curation_review(
            queue_path=queue_path,
            ids=["rec_001"],
            output_path=output_path,
        )

        self.assert_sources_unmutated(queue_path, snapshot)
        self.assertTrue(output_path.is_dir())
        self.assertEqual(summary["status"], "REVIEW_PENDING")
        self.assertFalse(summary["accepted"])
        self.assertIsNone(summary["project_split"])
        self.assertEqual(summary["images_rendered"], 1)
        self.assertEqual(summary["total_boxes"], 2)

        # Verify manifest.json
        manifest_file = output_path / "manifest.json"
        self.assertTrue(manifest_file.is_file())
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

        self.assertEqual(manifest["status"], "REVIEW_PENDING")
        self.assertFalse(manifest["accepted"])
        self.assertIsNone(manifest["project_split"])
        self.assertEqual(len(manifest["records"]), 1)

        rec = manifest["records"][0]
        self.assertEqual(rec["id"], "rec_001")
        self.assertEqual(rec["status"], "REVIEW_PENDING")
        self.assertFalse(rec["accepted"])
        self.assertIsNone(rec["project_split"])
        self.assertEqual(rec["file_sha256"], self.file_sha256)
        self.assertEqual(rec["label_sha256"], self.label_sha256)
        self.assertEqual(rec["mapped_boxes_sha256"], self.mapped_boxes_sha256)
        self.assertEqual(rec["width"], 200)
        self.assertEqual(rec["height"], 150)

        # Check geometry:
        # Box 1: [0.4, 0.4, 0.2, 0.2] in 200x150
        # x1 = floor((0.4 - 0.1) * 200) = 60
        # y1 = floor((0.4 - 0.1) * 150) = 45
        # x2 = ceil((0.4 + 0.1) * 200) = 100
        # y2 = ceil((0.4 + 0.1) * 150) = 75
        box1 = rec["boxes"][0]
        self.assertEqual(box1["box_index"], 1)
        self.assertEqual(box1["class_id"], 0)
        self.assertEqual(box1["name"], "hat")
        self.assertEqual(box1["pixel_bbox"], [60, 45, 100, 75])

        # Box 2: [0.5, 0.5, 0.4, 0.6] in 200x150
        # x1 = floor((0.5 - 0.2) * 200) = 60
        # y1 = floor((0.5 - 0.3) * 150) = 30
        # x2 = ceil((0.5 + 0.2) * 200) = 140
        # y2 = ceil((0.5 + 0.3) * 150) = 120
        box2 = rec["boxes"][1]
        self.assertEqual(box2["box_index"], 2)
        self.assertEqual(box2["class_id"], 1)
        self.assertEqual(box2["name"], "person")
        self.assertEqual(box2["pixel_bbox"], [60, 30, 140, 120])

        # Verify rendered PNGs
        orig_png = output_path / rec["paths"]["original"]
        overlay_png = output_path / rec["paths"]["overlay"]
        atlas_png = output_path / rec["paths"]["atlas"]

        self.assertTrue(orig_png.is_file())
        self.assertTrue(overlay_png.is_file())
        self.assertTrue(atlas_png.is_file())

        with Image.open(orig_png) as img:
            self.assertEqual(img.size, (200, 150))
            self.assertEqual(img.mode, "RGB")
        with Image.open(overlay_png) as img:
            self.assertEqual(img.size, (200, 150))  # strictly not upscaled
            self.assertEqual(img.mode, "RGB")
        with Image.open(atlas_png) as img:
            self.assertEqual(img.mode, "RGB")
            self.assertGreater(img.width, 0)
            self.assertGreater(img.height, 0)

    def test_wrong_image_sha256_rejected(self) -> None:
        """Test wrong file_sha256 raises ValueError and creates no output."""
        bad_rec = copy.deepcopy(self.valid_record)
        bad_rec["file_sha256"] = "0" * 64
        queue_path, output_path, snapshot = self.create_case([bad_rec])

        with self.assertRaises(ValueError):
            renderer.render_curation_review(queue_path, ["rec_001"], output_path)

        self.assertFalse(output_path.exists())
        self.assert_sources_unmutated(queue_path, snapshot)

    def test_wrong_label_sha256_rejected(self) -> None:
        """Test wrong label_sha256 raises ValueError and creates no output."""
        bad_rec = copy.deepcopy(self.valid_record)
        bad_rec["label_sha256"] = "1" * 64
        queue_path, output_path, snapshot = self.create_case([bad_rec])

        with self.assertRaises(ValueError):
            renderer.render_curation_review(queue_path, ["rec_001"], output_path)

        self.assertFalse(output_path.exists())
        self.assert_sources_unmutated(queue_path, snapshot)

    def test_wrong_mapped_boxes_sha256_rejected(self) -> None:
        """Test wrong mapped_boxes_sha256 raises ValueError and creates no output."""
        bad_rec = copy.deepcopy(self.valid_record)
        bad_rec["mapped_boxes_sha256"] = "2" * 64
        queue_path, output_path, snapshot = self.create_case([bad_rec])

        with self.assertRaises(ValueError):
            renderer.render_curation_review(queue_path, ["rec_001"], output_path)

        self.assertFalse(output_path.exists())
        self.assert_sources_unmutated(queue_path, snapshot)

    def test_dimension_mismatch_rejected(self) -> None:
        """Test width/height mismatch with actual image raises ValueError."""
        for dim_key, bad_val in [("width", 300), ("height", 400)]:
            with self.subTest(dim=dim_key):
                bad_rec = copy.deepcopy(self.valid_record)
                bad_rec[dim_key] = bad_val
                queue_path, output_path, snapshot = self.create_case([bad_rec])

                with self.assertRaises(ValueError):
                    renderer.render_curation_review(queue_path, ["rec_001"], output_path)

                self.assertFalse(output_path.exists())
                self.assert_sources_unmutated(queue_path, snapshot)

    def test_nan_and_inf_coordinates_rejected(self) -> None:
        """Test NaN or infinite coordinates in bbox raise ValueError."""
        for bad_coord in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(coord=bad_coord):
                bad_rec = copy.deepcopy(self.valid_record)
                bad_rec["mapped_boxes"][0]["bbox"] = [bad_coord, 0.4, 0.2, 0.2]
                bad_rec["mapped_boxes_sha256"] = renderer.compute_mapped_boxes_sha256(bad_rec["mapped_boxes"])
                queue_path, output_path, snapshot = self.create_case([bad_rec])

                with self.assertRaises(ValueError):
                    renderer.render_curation_review(queue_path, ["rec_001"], output_path)

                self.assertFalse(output_path.exists())
                self.assert_sources_unmutated(queue_path, snapshot)

    def test_out_of_bounds_bbox_rejected(self) -> None:
        """Test bounding boxes outside [0, 1] raise ValueError."""
        out_boxes = [
            [-0.1, 0.5, 0.2, 0.2],   # cx negative
            [1.2, 0.5, 0.2, 0.2],    # cx > 1
            [0.1, 0.5, 0.4, 0.2],    # x1 = 0.1 - 0.2 = -0.1 < 0
            [0.9, 0.5, 0.4, 0.2],    # x2 = 0.9 + 0.2 = 1.1 > 1
            [0.5, 0.1, 0.2, 0.4],    # y1 = 0.1 - 0.2 = -0.1 < 0
            [0.5, 0.9, 0.2, 0.4],    # y2 = 0.9 + 0.2 = 1.1 > 1
        ]
        for bbox in out_boxes:
            with self.subTest(bbox=bbox):
                bad_rec = copy.deepcopy(self.valid_record)
                bad_rec["mapped_boxes"][0]["bbox"] = bbox
                bad_rec["mapped_boxes_sha256"] = renderer.compute_mapped_boxes_sha256(bad_rec["mapped_boxes"])
                queue_path, output_path, snapshot = self.create_case([bad_rec])

                with self.assertRaises(ValueError):
                    renderer.render_curation_review(queue_path, ["rec_001"], output_path)

                self.assertFalse(output_path.exists())
                self.assert_sources_unmutated(queue_path, snapshot)

    def test_wrong_class_id_and_name_correspondence(self) -> None:
        """Test invalid class_id or name/class mismatch raises ValueError."""
        test_cases = [
            (2, "hat"),        # invalid class_id
            (-1, "hat"),       # negative class_id
            (0, "person"),     # mismatch: 0 is hat, not person
            (1, "hat"),        # mismatch: 1 is person, not hat
            (0, "unknown"),    # invalid class name
        ]
        for cid, name in test_cases:
            with self.subTest(class_id=cid, name=name):
                bad_rec = copy.deepcopy(self.valid_record)
                bad_rec["mapped_boxes"][0]["class_id"] = cid
                bad_rec["mapped_boxes"][0]["name"] = name
                bad_rec["mapped_boxes_sha256"] = renderer.compute_mapped_boxes_sha256(bad_rec["mapped_boxes"])
                queue_path, output_path, snapshot = self.create_case([bad_rec])

                with self.assertRaises(ValueError):
                    renderer.render_curation_review(queue_path, ["rec_001"], output_path)

                self.assertFalse(output_path.exists())
                self.assert_sources_unmutated(queue_path, snapshot)

    def test_missing_requested_id_rejected(self) -> None:
        """Test requesting an ID not in the queue raises ValueError."""
        queue_path, output_path, snapshot = self.create_case()

        with self.assertRaises(ValueError):
            renderer.render_curation_review(queue_path, ["non_existent_id"], output_path)

        self.assertFalse(output_path.exists())
        self.assert_sources_unmutated(queue_path, snapshot)

    def test_duplicate_requested_ids_rejected(self) -> None:
        """Test duplicate IDs in the request list raises ValueError."""
        queue_path, output_path, snapshot = self.create_case()

        with self.assertRaises(ValueError):
            renderer.render_curation_review(queue_path, ["rec_001", "rec_001"], output_path)

        self.assertFalse(output_path.exists())
        self.assert_sources_unmutated(queue_path, snapshot)

    def test_empty_requested_ids_rejected(self) -> None:
        """Test empty list of IDs raises ValueError."""
        queue_path, output_path, snapshot = self.create_case()

        with self.assertRaises(ValueError):
            renderer.render_curation_review(queue_path, [], output_path)

        self.assertFalse(output_path.exists())
        self.assert_sources_unmutated(queue_path, snapshot)

    def test_unsafe_ids_rejected(self) -> None:
        """Test path traversal or special characters in IDs raise ValueError."""
        unsafe_ids = [
            "../escape",
            "..\\escape",
            "/absolute",
            "dir/name",
            "dir\\name",
            "foo:bar",
            "foo*bar",
            "..",
            ".",
            ".hidden",
            "trailing.",
            "   ",
            "has space",
            "null\0byte",
        ]
        queue_path, output_path, snapshot = self.create_case()

        for uid in unsafe_ids:
            with self.subTest(unsafe_id=uid):
                with self.assertRaises(ValueError):
                    renderer.render_curation_review(queue_path, [uid], output_path)

                self.assertFalse(output_path.exists())
                self.assert_sources_unmutated(queue_path, snapshot)

    def test_duplicate_queue_id_rejected(self) -> None:
        """Test duplicate IDs within the queue file raise ValueError."""
        rec1 = copy.deepcopy(self.valid_record)
        rec2 = copy.deepcopy(self.valid_record)
        queue_path, output_path, snapshot = self.create_case([rec1, rec2])

        with self.assertRaises(ValueError):
            renderer.render_curation_review(queue_path, ["rec_001"], output_path)

        self.assertFalse(output_path.exists())
        self.assert_sources_unmutated(queue_path, snapshot)

    def test_existing_output_refuses_overwrite(self) -> None:
        """Test that existing output directory refuses to overwrite."""
        queue_path, output_path, snapshot = self.create_case()
        output_path.mkdir(parents=True, exist_ok=True)
        guard_file = output_path / "sentinel.txt"
        guard_file.write_text("pre-existing content", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            renderer.render_curation_review(queue_path, ["rec_001"], output_path)

        # Sentinel file still present and intact
        self.assertEqual(guard_file.read_text(encoding="utf-8"), "pre-existing content")
        self.assert_sources_unmutated(queue_path, snapshot)

    def test_directory_or_symlink_inputs_rejected(self) -> None:
        """Test directories or symlinks passed as file inputs are rejected."""
        # 1. Queue is a directory
        queue_dir = self.root / "queue_as_dir"
        queue_dir.mkdir(parents=True, exist_ok=True)
        out_dir = self.root / "out1"
        with self.assertRaises(ValueError):
            renderer.render_curation_review(queue_dir, ["rec_001"], out_dir)
        self.assertFalse(out_dir.exists())

        # 2. Image path is a directory
        bad_img_rec = copy.deepcopy(self.valid_record)
        dir_as_img = self.root / "img_dir"
        dir_as_img.mkdir(parents=True, exist_ok=True)
        bad_img_rec["resolved_image_path"] = str(dir_as_img)
        q2, out2, snap2 = self.create_case([bad_img_rec])
        with self.assertRaises(ValueError):
            renderer.render_curation_review(q2, ["rec_001"], out2)
        self.assertFalse(out2.exists())

        # 3. Symlink test (if supported by environment)
        try:
            symlink_queue = self.root / "symlink_queue.json"
            q_valid, out3, snap3 = self.create_case()
            symlink_queue.symlink_to(q_valid)
            with self.assertRaises(ValueError):
                renderer.render_curation_review(symlink_queue, ["rec_001"], out3)
            self.assertFalse(out3.exists())
        except (OSError, NotImplementedError):
            pass  # Symlink privileges may not be available on all Windows setups

    def test_cli_invocation_and_summary(self) -> None:
        """Test main CLI entrypoint prints compact summary and exits with 0."""
        queue_path, output_path, snapshot = self.create_case()

        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_buf
            ret = renderer.main([
                "--queue", str(queue_path),
                "--ids", "rec_001",
                "--output", str(output_path),
            ])
        finally:
            sys.stdout = old_stdout

        self.assertEqual(ret, 0)
        self.assert_sources_unmutated(queue_path, snapshot)
        self.assertTrue(output_path.is_dir())
        output_text = stdout_buf.getvalue()
        self.assertIn("Rendered curation review packet", output_text)
        self.assertIn("REVIEW_PENDING", output_text)

    def test_empty_mapped_boxes_rendering(self) -> None:
        """Test rendering an image with 0 mapped boxes."""
        rec_empty = copy.deepcopy(self.valid_record)
        rec_empty["id"] = "rec_empty"
        rec_empty["mapped_boxes"] = []
        rec_empty["mapped_boxes_sha256"] = renderer.compute_mapped_boxes_sha256([])

        queue_path, output_path, snapshot = self.create_case([rec_empty])

        summary = renderer.render_curation_review(queue_path, ["rec_empty"], output_path)

        self.assert_sources_unmutated(queue_path, snapshot)
        self.assertEqual(summary["total_boxes"], 0)
        manifest = json.loads((output_path / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["records"][0]["boxes"]), 0)
        self.assertTrue((output_path / "rec_empty/atlas.png").is_file())


if __name__ == "__main__":
    unittest.main()

