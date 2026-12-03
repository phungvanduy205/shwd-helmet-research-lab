"""Unit tests for audit_dataset_lineage helper."""
from __future__ import annotations

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.audit_dataset_lineage import audit_overlap


class TestAuditDatasetLineage(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _create_dataset(
        self,
        name: str,
        manifest_rows: list[dict[str, str]],
        files: dict[str, bytes] | None = None,
    ) -> Path:
        ds_dir = self.root / name
        ds_dir.mkdir(parents=True, exist_ok=True)
        reports_dir = ds_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        manifest_path = reports_dir / "split_manifest.csv"
        with open(manifest_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
            writer.writeheader()
            for r in manifest_rows:
                writer.writerow(r)

        if files:
            for rel_path, data in files.items():
                p = ds_dir / rel_path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)

        return ds_dir

    def test_renamed_identical_cross_split_flagged(self) -> None:
        common_bytes = b"identical-image-bytes-sample-12345"
        anc_dir = self._create_dataset(
            "ancestor_ds",
            [
                {"id": "a1", "split": "train", "output_image": "images/train/orig.jpg", "output_label": "labels/train/orig.txt"},
            ],
            {"images/train/orig.jpg": common_bytes},
        )
        eval_dir = self._create_dataset(
            "eval_ds",
            [
                {"id": "e1", "split": "val", "output_image": "images/val/renamed.jpg", "output_label": "labels/val/renamed.txt"},
                {"id": "e2", "split": "test", "output_image": "images/test/clean.jpg", "output_label": "labels/test/clean.txt"},
            ],
            {
                "images/val/renamed.jpg": common_bytes,
                "images/test/clean.jpg": b"distinct-test-bytes",
            },
        )

        res = audit_overlap(eval_dir, [anc_dir])
        self.assertEqual(res["status"], "failed")
        self.assertEqual(res["overlapCounts"], {"val": 1, "test": 0})
        self.assertEqual(len(res["overlaps"]), 1)
        overlap = res["overlaps"][0]
        self.assertEqual(overlap["split"], "val")
        self.assertEqual(overlap["image"], "images/val/renamed.jpg")
        self.assertEqual(overlap["ancestorImage"], "images/train/orig.jpg")
        self.assertEqual(overlap["sha256"], hashlib.sha256(common_bytes).hexdigest())
        self.assertEqual(res["protocol"], "exact-image-sha256-ancestor-train-v1")
        self.assertEqual(res["scope"], "exact-byte-only")

    def test_train_vs_train_okay(self) -> None:
        train_bytes = b"shared-training-bytes-between-runs"
        anc_dir = self._create_dataset(
            "ancestor_ds",
            [
                {"id": "a1", "split": "train", "output_image": "images/train/shared.jpg", "output_label": "labels/train/shared.txt"},
            ],
            {"images/train/shared.jpg": train_bytes},
        )
        eval_dir = self._create_dataset(
            "eval_ds",
            [
                {"id": "e1", "split": "train", "output_image": "images/train/shared.jpg", "output_label": "labels/train/shared.txt"},
                {"id": "e2", "split": "val", "output_image": "images/val/v1.jpg", "output_label": "labels/val/v1.txt"},
                {"id": "e3", "split": "test", "output_image": "images/test/t1.jpg", "output_label": "labels/test/t1.txt"},
            ],
            {
                "images/train/shared.jpg": train_bytes,
                "images/val/v1.jpg": b"unique-val-bytes",
                "images/test/t1.jpg": b"unique-test-bytes",
            },
        )

        res = audit_overlap(eval_dir, [anc_dir])
        self.assertEqual(res["status"], "passed")
        self.assertEqual(res["overlapCounts"], {"val": 0, "test": 0})
        self.assertEqual(res["overlaps"], [])
        self.assertEqual(res["protocol"], "exact-image-sha256-ancestor-train-v1")
        self.assertEqual(res["scope"], "exact-byte-only")

    def test_missing_ancestor_fails(self) -> None:
        eval_dir = self._create_dataset(
            "eval_ds",
            [{"id": "e1", "split": "val", "output_image": "images/val/v1.jpg", "output_label": "labels/val/v1.txt"}],
            {"images/val/v1.jpg": b"val-bytes"},
        )
        missing_anc = self.root / "does_not_exist"
        with self.assertRaises(FileNotFoundError):
            audit_overlap(eval_dir, [missing_anc])

        with self.assertRaises(ValueError):
            audit_overlap(eval_dir, [])

        empty_anc = self.root / "empty_anc"
        empty_anc.mkdir()
        with self.assertRaises(FileNotFoundError):
            audit_overlap(eval_dir, [empty_anc])

    def test_malformed_traversal_fails(self) -> None:
        anc_dir = self._create_dataset(
            "ancestor_ds",
            [{"id": "a1", "split": "train", "output_image": "images/train/a.jpg", "output_label": "labels/train/a.txt"}],
            {"images/train/a.jpg": b"anc-bytes"},
        )
        traversal_attempts = [
            "images/val/../../outside.jpg",
            "images/../val/v.jpg",
            "/images/val/v.jpg",
            "images/val/sub/v.jpg",
            "images/val/..",
        ]
        for bad_path in traversal_attempts:
            bad_dir = self._create_dataset(
                f"bad_eval_{abs(hash(bad_path))}",
                [{"id": "b1", "split": "val", "output_image": bad_path, "output_label": "labels/val/b.txt"}],
            )
            with self.assertRaises(ValueError):
                audit_overlap(bad_dir, [anc_dir])

    def test_val_test_image_bytes_not_read_from_ancestor(self) -> None:
        # Ancestor manifest lists val and test images, but those files DO NOT exist on disk.
        anc_dir = self._create_dataset(
            "ancestor_ds",
            [
                {"id": "a1", "split": "train", "output_image": "images/train/t.jpg", "output_label": "labels/train/t.txt"},
                {"id": "a2", "split": "val", "output_image": "images/val/anc_val_missing.jpg", "output_label": "labels/val/anc_val.txt"},
                {"id": "a3", "split": "test", "output_image": "images/test/anc_test_missing.jpg", "output_label": "labels/test/anc_test.txt"},
            ],
            {"images/train/t.jpg": b"anc-train-bytes"},
            # Notice images/val/anc_val_missing.jpg and images/test/anc_test_missing.jpg are NOT in files!
        )
        eval_dir = self._create_dataset(
            "eval_ds",
            [
                {"id": "e1", "split": "val", "output_image": "images/val/v.jpg", "output_label": "labels/val/v.txt"},
                {"id": "e2", "split": "test", "output_image": "images/test/t.jpg", "output_label": "labels/test/t.txt"},
            ],
            {
                "images/val/v.jpg": b"unique-val-data",
                "images/test/t.jpg": b"unique-test-data",
            },
        )
        # Audit must succeed without error because ancestor val and test images are never read.
        res = audit_overlap(eval_dir, [anc_dir])
        self.assertEqual(res["status"], "passed")
        self.assertEqual(res["overlapCounts"], {"val": 0, "test": 0})

    def test_missing_evaluation_train_images_does_not_fail(self) -> None:
        # Evaluation manifest lists a train image, but that train image file DOES NOT exist on disk.
        anc_dir = self._create_dataset(
            "ancestor_ds",
            [{"id": "a1", "split": "train", "output_image": "images/train/a.jpg", "output_label": "labels/train/a.txt"}],
            {"images/train/a.jpg": b"anc-train-bytes"},
        )
        eval_dir = self._create_dataset(
            "eval_ds",
            [
                {"id": "e1", "split": "train", "output_image": "images/train/eval_train_missing.jpg", "output_label": "labels/train/eval_train.txt"},
                {"id": "e2", "split": "val", "output_image": "images/val/v.jpg", "output_label": "labels/val/v.txt"},
                {"id": "e3", "split": "test", "output_image": "images/test/t.jpg", "output_label": "labels/test/t.txt"},
            ],
            {
                # Notice images/train/eval_train_missing.jpg is NOT in files!
                "images/val/v.jpg": b"unique-val-data",
                "images/test/t.jpg": b"unique-test-data",
            },
        )
        # Audit must succeed without error because candidate train images are forbidden to be read.
        res = audit_overlap(eval_dir, [anc_dir])
        self.assertEqual(res["status"], "passed")
        self.assertEqual(res["overlapCounts"], {"val": 0, "test": 0})


if __name__ == "__main__":
    unittest.main()
