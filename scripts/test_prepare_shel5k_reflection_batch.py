#!/usr/bin/env python3
"""Unit tests for SHEL5K reflection crop batch preparation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from PIL import Image

from scripts.prepare_shel5k_reflection_batch import (
    compute_file_sha256,
    prepare_shel5k_reflection_batch,
)


def _make_test_image(path: Path, width: int = 100, height: int = 100) -> None:
    """Create a synthetic image with vertical padding (black on top/bottom, red in middle)."""
    im = Image.new("RGB", (width, height), (0, 0, 0))
    # Fill middle region (e.g. y 20..80) with a distinct pattern
    for y in range(20, min(80, height)):
        for x in range(width):
            im.putpixel((x, y), (200, (x * 2) % 256, (y * 3) % 256))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="PNG")


class TestPrepareShel5kReflectionBatch(unittest.TestCase):
    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp(prefix="test_shel5k_prep_")
        self.addCleanup(lambda: shutil.rmtree(self.test_dir, ignore_errors=True))
        self.root = Path(self.test_dir)
        self.packet_dir = self.root / "packet"
        self.images_dir = self.packet_dir / "images"
        self.images_dir.mkdir(parents=True)
        self.queue_file = self.root / "reflection-queue.json"

    def _create_synthetic_environment(self, count: int = 20) -> list[dict]:
        queue_rows = []
        for i in range(count):
            img_id = f"test_{i:04d}"
            img_path = self.images_dir / f"{img_id}.png"
            _make_test_image(img_path, 100, 100)

            # Box 0: inside content (class 0: 20..40, 30..50)
            # Box 1: inside content (class 1: 60..80, 40..70)
            # Box 2: inside padding (class 0: 10..30, 5..15) -> will be removed by crop [0, 20, 100, 80]
            mapped_boxes = [
                {
                    "class_id": 0,
                    "source_xyxy": [20.0, 30.0, 40.0, 50.0],
                    "bbox": [0.3, 0.4, 0.2, 0.2],
                },
                {
                    "class_id": 1,
                    "source_xyxy": [60.0, 40.0, 80.0, 70.0],
                    "bbox": [0.7, 0.55, 0.2, 0.3],
                },
                {
                    "class_id": 0,
                    "source_xyxy": [10.0, 5.0, 30.0, 15.0],
                    "bbox": [0.2, 0.1, 0.2, 0.1],
                },
            ]

            row = {
                "id": img_id,
                "source_width": 100,
                "source_height": 100,
                "width": 100,
                "height": 100,
                "reflection_proposal": {
                    "detected": True,
                    "crop_xyxy": [0, 20, 100, 80],
                },
                "mapped_boxes": mapped_boxes,
                "class_counts": {"0": 2, "1": 1},
                "archive_annotation_member": f"ann_{i:04d}.xml",
                "source_annotation_sha256": "fake_ann_sha",
            }
            queue_rows.append(row)

        self.queue_file.write_text(json.dumps(queue_rows), encoding="utf-8")
        return queue_rows

    def test_materialize_reflection_batch_success_and_invariants(self) -> None:
        self._create_synthetic_environment(20)
        output_dir = self.root / "output_batch"

        # Record original image bytes and hashes before execution
        orig_img_path = self.images_dir / "test_0000.png"
        orig_bytes = orig_img_path.read_bytes()
        orig_sha = compute_file_sha256(orig_img_path)

        payload = prepare_shel5k_reflection_batch(
            queue_path=self.queue_file,
            packet_path=self.packet_dir,
            output_path=output_dir,
            limit=20,
            render_pages=False,
        )

        # 1. Output directory and files created
        self.assertTrue(output_dir.is_dir())
        self.assertTrue((output_dir / "reviewed-supplement.json").is_file())
        self.assertTrue((output_dir / "summary.json").is_file())

        # 2. Original bytes on disk remain completely immutable
        self.assertEqual(orig_img_path.read_bytes(), orig_bytes)
        self.assertEqual(compute_file_sha256(orig_img_path), orig_sha)

        # 3. Exactly 20 records with 14:3:3 split
        records = payload["records"]
        self.assertEqual(len(records), 20)
        train_count = sum(1 for r in records if r["split"] == "train")
        val_count = sum(1 for r in records if r["split"] == "val")
        test_count = sum(1 for r in records if r["split"] == "test")
        self.assertEqual((train_count, val_count, test_count), (14, 3, 3))

        # 4. First record verification
        r0 = records[0]
        self.assertEqual(r0["status"], "PENDING_VISUAL_REVIEW")
        self.assertFalse(r0["accepted"])
        self.assertFalse(r0["visual_review_passed"])
        self.assertFalse(r0["annotation_review_passed"])
        self.assertFalse(r0["duplicate_review_passed"])

        # source_image and image MUST point to cropped materialized image
        out_image_path = Path(r0["source_image"])
        self.assertEqual(r0["source_image"], r0["image"])
        self.assertEqual(out_image_path, output_dir / "images" / "test_0000.png")
        self.assertTrue(out_image_path.is_file())

        # source_label and label MUST point to transformed label
        out_label_path = Path(r0["source_label"])
        self.assertEqual(r0["source_label"], r0["label"])
        self.assertEqual(out_label_path, output_dir / "labels" / "test_0000.txt")
        self.assertTrue(out_label_path.is_file())

        # Verify crop dimensions
        self.assertEqual(r0["width"], 100)
        self.assertEqual(r0["height"], 60)
        with Image.open(out_image_path) as im:
            self.assertEqual(im.size, (100, 60))

        # Verify hashes match generated file bytes
        self.assertEqual(r0["sha256"], compute_file_sha256(out_image_path))
        self.assertEqual(r0["label_sha256"], compute_file_sha256(out_label_path))

        # Verify provenance fields
        prov = r0["provenance"]
        self.assertEqual(prov["uncropped_source_image"], str(orig_img_path.resolve()))
        self.assertEqual(prov["uncropped_source_image_sha256"], orig_sha)
        self.assertEqual(prov["uncropped_source_width"], 100)
        self.assertEqual(prov["uncropped_source_height"], 100)
        self.assertEqual(prov["crop_xyxy"], [0, 20, 100, 80])

        # Verify manually computed YOLO coordinates
        # Original:
        # Box 0: [20, 30, 40, 50] inside crop [0, 20, 100, 80]
        # -> tx1=20, ty1=10, tx2=40, ty2=30 in 100x60
        # -> cx=30/100=0.3, cy=20/60=1/3, w=20/100=0.2, h=20/60=1/3
        # Box 1: [60, 40, 80, 70] inside crop [0, 20, 100, 80]
        # -> tx1=60, ty1=20, tx2=80, ty2=50 in 100x60
        # -> cx=70/100=0.7, cy=35/60=7/12, w=20/100=0.2, h=30/60=0.5
        # Box 2: [10, 5, 30, 15] is removed (removed_boxes == 1)
        self.assertEqual(r0["removed_boxes"], 1)
        self.assertEqual(r0["mapped_box_count"], 2)

        label_lines = out_label_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(label_lines), 2)

        p0 = [float(x) for x in label_lines[0].split()]
        self.assertEqual(int(p0[0]), 0)
        self.assertAlmostEqual(p0[1], 0.3, places=6)
        self.assertAlmostEqual(p0[2], 20.0 / 60.0, places=6)
        self.assertAlmostEqual(p0[3], 0.2, places=6)
        self.assertAlmostEqual(p0[4], 20.0 / 60.0, places=6)

        p1 = [float(x) for x in label_lines[1].split()]
        self.assertEqual(int(p1[0]), 1)
        self.assertAlmostEqual(p1[1], 0.7, places=6)
        self.assertAlmostEqual(p1[2], 35.0 / 60.0, places=6)
        self.assertAlmostEqual(p1[3], 0.2, places=6)
        self.assertAlmostEqual(p1[4], 0.5, places=6)

    def test_refuse_dimension_mismatch_before_writing(self) -> None:
        self._create_synthetic_environment(20)
        # Mutate row declared dimensions to not match actual PIL image (100x100)
        queue = json.loads(self.queue_file.read_text(encoding="utf-8"))
        queue[0]["source_width"] = 120
        self.queue_file.write_text(json.dumps(queue), encoding="utf-8")

        output_dir = self.root / "output_mismatch"
        with self.assertRaises(ValueError) as ctx:
            prepare_shel5k_reflection_batch(
                queue_path=self.queue_file,
                packet_path=self.packet_dir,
                output_path=output_dir,
                limit=20,
            )
        self.assertIn("Source image dimensions mismatch", str(ctx.exception))
        # Ensure output directory was NOT created
        self.assertFalse(output_dir.exists())

    def test_refuse_out_of_bounds_crop_before_writing(self) -> None:
        self._create_synthetic_environment(20)
        # Mutate crop to extend beyond real image boundaries (x2 = 120 > 100)
        queue = json.loads(self.queue_file.read_text(encoding="utf-8"))
        queue[0]["reflection_proposal"]["crop_xyxy"] = [0, 20, 120, 80]
        self.queue_file.write_text(json.dumps(queue), encoding="utf-8")

        output_dir = self.root / "output_oob"
        with self.assertRaises(ValueError) as ctx:
            prepare_shel5k_reflection_batch(
                queue_path=self.queue_file,
                packet_path=self.packet_dir,
                output_path=output_dir,
                limit=20,
            )
        self.assertIn("outside real dimensions", str(ctx.exception))
        self.assertFalse(output_dir.exists())

    def test_refuse_existing_output_directory(self) -> None:
        self._create_synthetic_environment(20)
        output_dir = self.root / "existing_dir"
        output_dir.mkdir(parents=True)

        with self.assertRaises(FileExistsError):
            prepare_shel5k_reflection_batch(
                queue_path=self.queue_file,
                packet_path=self.packet_dir,
                output_path=output_dir,
                limit=20,
            )

    def test_original_source_xyxy_restored_avoiding_double_crop(self) -> None:
        self._create_synthetic_environment(20)
        queue = json.loads(self.queue_file.read_text(encoding="utf-8"))

        # Simulate a box that was previously cropped in source_xyxy, but retains original_source_xyxy
        # Original: y1=30, y2=50. If cropped at cy1=20: y1=10, y2=30.
        # If double-cropped, y1 would become -10.
        queue[0]["mapped_boxes"][0]["original_source_xyxy"] = [20.0, 30.0, 40.0, 50.0]
        queue[0]["mapped_boxes"][0]["source_xyxy"] = [20.0, 10.0, 40.0, 30.0]
        self.queue_file.write_text(json.dumps(queue), encoding="utf-8")

        output_dir = self.root / "output_restore"
        payload = prepare_shel5k_reflection_batch(
            queue_path=self.queue_file,
            packet_path=self.packet_dir,
            output_path=output_dir,
            limit=20,
            render_pages=False,
        )

        r0_label = Path(payload["records"][0]["source_label"])
        lines = r0_label.read_text(encoding="utf-8").strip().splitlines()
        p0 = [float(x) for x in lines[0].split()]
        # cy must still be 20/60 = 0.3333333333, not double-cropped
        self.assertAlmostEqual(p0[2], 20.0 / 60.0, places=6)

    def test_exclude_paths_handling(self) -> None:
        self._create_synthetic_environment(22)
        exclude_file = self.root / "exclude.json"
        exclude_file.write_text(
            json.dumps({"records": [{"id": "shel5k_v4_test_0000"}, {"id": "shel5k_v4_test_0001"}]}),
            encoding="utf-8",
        )

        output_dir = self.root / "output_exclude"
        payload = prepare_shel5k_reflection_batch(
            queue_path=self.queue_file,
            packet_path=self.packet_dir,
            output_path=output_dir,
            limit=20,
            exclude_paths=[exclude_file],
            render_pages=False,
        )

        record_ids = [r["source_id"] for r in payload["records"]]
        self.assertNotIn("test_0000", record_ids)
        self.assertNotIn("test_0001", record_ids)
        self.assertEqual(len(record_ids), 20)

    def test_limit_must_be_positive_multiple_of_20(self) -> None:
        self._create_synthetic_environment(20)
        output_dir = self.root / "output_limit"
        for bad_limit in (0, -20, 15, 25):
            with self.subTest(limit=bad_limit):
                with self.assertRaises(ValueError):
                    prepare_shel5k_reflection_batch(
                        queue_path=self.queue_file,
                        packet_path=self.packet_dir,
                        output_path=output_dir,
                        limit=bad_limit,
                    )

    def test_refuse_fractional_bool_str_dimensions_before_writing(self) -> None:
        bad_values = [100.5, True, "100"]
        for key in ("source_width", "width"):
            for bad_val in bad_values:
                with self.subTest(key=key, bad_val=bad_val):
                    self._create_synthetic_environment(20)
                    queue = json.loads(self.queue_file.read_text(encoding="utf-8"))
                    queue[0][key] = bad_val
                    self.queue_file.write_text(json.dumps(queue), encoding="utf-8")

                    output_dir = self.root / f"out_bad_dim_{key}_{type(bad_val).__name__}"
                    with self.assertRaises(ValueError):
                        prepare_shel5k_reflection_batch(
                            queue_path=self.queue_file,
                            packet_path=self.packet_dir,
                            output_path=output_dir,
                            limit=20,
                        )
                    self.assertFalse(output_dir.exists())

    def test_refuse_fractional_bool_str_crop_before_writing(self) -> None:
        bad_crops = [
            [0.5, 20, 100, 80],
            [0, 20.5, 100, 80],
            [0, 20, True, 80],
            [0, "20", 100, 80],
        ]
        for bad_crop in bad_crops:
            with self.subTest(bad_crop=bad_crop):
                self._create_synthetic_environment(20)
                queue = json.loads(self.queue_file.read_text(encoding="utf-8"))
                queue[0]["reflection_proposal"]["crop_xyxy"] = bad_crop
                self.queue_file.write_text(json.dumps(queue), encoding="utf-8")

                output_dir = self.root / f"out_bad_crop_{type(bad_crop[0]).__name__}"
                with self.assertRaises(ValueError):
                    prepare_shel5k_reflection_batch(
                        queue_path=self.queue_file,
                        packet_path=self.packet_dir,
                        output_path=output_dir,
                        limit=20,
                    )
                self.assertFalse(output_dir.exists())

    def test_inconsistent_provided_bbox_and_source_xyxy_excluded_from_batch(self) -> None:
        # Create 21 items; item 0 has corrupted bbox inconsistent with source_xyxy
        self._create_synthetic_environment(21)
        queue = json.loads(self.queue_file.read_text(encoding="utf-8"))
        # Box 0 has source_xyxy [20, 30, 40, 50], expected bbox [0.3, 0.4, 0.2, 0.2]
        # Corrupt bbox to [0.9, 0.9, 0.2, 0.2]
        queue[0]["mapped_boxes"][0]["bbox"] = [0.9, 0.9, 0.2, 0.2]
        self.queue_file.write_text(json.dumps(queue), encoding="utf-8")

        output_dir = self.root / "out_inconsistent_box"
        payload = prepare_shel5k_reflection_batch(
            queue_path=self.queue_file,
            packet_path=self.packet_dir,
            output_path=output_dir,
            limit=20,
            render_pages=False,
        )
        record_ids = [r["source_id"] for r in payload["records"]]
        self.assertNotIn("test_0000", record_ids)
        self.assertEqual(len(record_ids), 20)

    def test_inconsistent_provided_bbox_refuses_when_under_limit(self) -> None:
        # Create exactly 20 items; corrupting item 0 leaves only 19 valid candidates
        self._create_synthetic_environment(20)
        queue = json.loads(self.queue_file.read_text(encoding="utf-8"))
        queue[0]["mapped_boxes"][0]["bbox"] = [0.9, 0.9, 0.2, 0.2]
        self.queue_file.write_text(json.dumps(queue), encoding="utf-8")

        output_dir = self.root / "out_under_limit"
        with self.assertRaises(ValueError) as ctx:
            prepare_shel5k_reflection_batch(
                queue_path=self.queue_file,
                packet_path=self.packet_dir,
                output_path=output_dir,
                limit=20,
                render_pages=False,
            )
        self.assertIn("Only 19 crop candidates available, requested 20", str(ctx.exception))
        self.assertFalse(output_dir.exists())


if __name__ == "__main__":
    unittest.main()