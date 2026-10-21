"""Integrity checks using temporary images, never research dataset artifacts."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.build_reviewed_headwear import (
    ValidationError,
    execute_build,
    preflight_records,
)


class ReviewedHeadwearTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.json"
        self.rows = []
        for i, split in enumerate(("train", "val", "test")):
            image = self.root / f"image{i}.png"
            Image.new("RGB", (20 + i, 15), (i * 70, 40, 80)).save(image)
            label = self.root / f"image{i}.txt"
            label.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            self.rows.append({
                "id": f"example{i}", "image_path": str(image), "label_path": str(label),
                "split": split, "source_group": f"scene{i}", "source": "fixture",
                "license": "fixture-only", "review_status": "accepted",
                "construction_context": True, "synthetic": False,
                "subtypes": ["worn_construction_hardhat"], "seen_by_weights": [],
                "origin": "supplement",
            })

    def preflight(self, rows=None):
        data = {"records": self.rows if rows is None else rows, "notes": ["Temporary fixture"]}
        return preflight_records(data, self.manifest, self.root / "output")

    def test_valid_export_preserves_source_and_reports_counts(self):
        records = self.preflight()
        execute_build({"records": self.rows, "notes": ["Temporary fixture"]},
                      self.manifest, self.root / "output", records)
        exported = json.loads((self.root / "output/statistics.json").read_text())
        self.assertEqual(exported["split_counts"]["total"], 3)
        self.assertTrue((self.root / "output/reports/split_manifest.csv").is_file())
        self.assertEqual((self.root / "output/images/train/example0.png").read_bytes(),
                         (self.root / "image0.png").read_bytes())

    def test_reject_path_traversal_and_windows_device_ids(self):
        for identifier in ("../escape", "a/b", "C:\\escape", "NUL.txt", "COM1", "trailing."):
            with self.subTest(identifier=identifier):
                rows = copy.deepcopy(self.rows)
                rows[0]["id"] = identifier
                with self.assertRaises(ValidationError):
                    self.preflight(rows)
        self.assertFalse((self.root / "output").exists())

    def test_reject_group_leakage_and_cross_split_duplicates(self):
        rows = copy.deepcopy(self.rows)
        rows[1]["source_group"] = rows[0]["source_group"]
        with self.assertRaises(ValidationError):
            self.preflight(rows)
        rows = copy.deepcopy(self.rows)
        rows[1]["image_path"] = rows[0]["image_path"]
        with self.assertRaises(ValidationError):
            self.preflight(rows)

    def test_reject_invalid_boxes_and_fractional_classes(self):
        for annotation in ("1.0 0.5 0.5 0.2 0.2", "0 nan 0.5 0.2 0.2", "0 0.9 0.5 0.4 0.2"):
            with self.subTest(annotation=annotation):
                (self.root / "image0.txt").write_text(annotation)
                with self.assertRaises(ValidationError):
                    self.preflight()

    def test_reject_synthetic_test_pending_and_unverified_subtypes(self):
        for updates in ({"synthetic": True}, {"review_status": "pending"},
                        {"subtypes": ["ordinary_hat_typo"]}, {"seen_by_weights": ["bad-sha"]}):
            with self.subTest(updates=updates):
                rows = copy.deepcopy(self.rows)
                rows[2].update(updates)
                with self.assertRaises(ValidationError):
                    self.preflight(rows)

    def test_pixel_hash_includes_dimensions(self):
        rows = copy.deepcopy(self.rows)
        Image.new("RGB", (10, 30), "black").save(self.root / "image0.png")
        Image.new("RGB", (15, 20), "black").save(self.root / "image1.png")
        self.assertEqual(len(self.preflight(rows)), 3)


if __name__ == "__main__":
    unittest.main()
