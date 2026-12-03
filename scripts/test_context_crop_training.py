"""Reject corrupted crop artifacts even when their own hashes were updated."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.context_crop_training import verify_context_crops
from scripts.prepare_train_context_crops import build_context_crops, sha256_file
from scripts.test_prepare_train_context_crops import create_synthetic_dataset


class ContextCropAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.dataset, digest, counts = create_synthetic_dataset(root)
        self.output = root / "crops"
        build_context_crops(self.dataset, self.output, expected_manifest_sha256=digest, expected_counts=counts)
        rows = json.loads((self.dataset / "manifest.json").read_text(encoding="utf-8"))
        self.plan = {
            "datasetManifestSha256": digest,
            "baseTrainPaths": [(self.dataset / row["image"]).as_posix()
                               for row in sorted(rows, key=lambda item: item["id"]) if row["split"] == "train"],
        }
        self.records = json.loads((self.output / "crop-manifest.json").read_text(encoding="utf-8"))

    def save_records(self):
        (self.output / "crop-manifest.json").write_text(json.dumps(self.records), encoding="utf-8")

    def test_builder_artifacts_validate_with_all_originals(self):
        result = verify_context_crops(self.output, self.dataset, self.plan)
        self.assertEqual(result["derivedImages"], 3)
        self.assertEqual(result["trainPaths"][:3], self.plan["baseTrainPaths"])
        self.assertEqual(len(result["trainPaths"]), 6)

    def test_changed_pixels_fail_even_with_updated_crop_hash(self):
        path = self.output / self.records[0]["image"]
        with Image.open(path) as source:
            crop = source.convert("RGB")
        crop.putpixel((0, 0), (255, 0, 0))
        crop.save(path)
        self.records[0]["sha256"] = sha256_file(path)
        self.save_records()
        with self.assertRaisesRegex(ValueError, "pixels do not match"):
            verify_context_crops(self.output, self.dataset, self.plan)

    def test_class_swap_fails_even_with_consistent_manifest_counts(self):
        path = self.output / self.records[0]["label"]
        fields = path.read_text(encoding="utf-8").split()
        fields[0] = "1"
        path.write_text(" ".join(fields) + "\n", encoding="utf-8")
        self.records[0]["label_sha256"] = sha256_file(path)
        self.records[0]["class_counts"] = {"0": 0, "1": 1}
        self.save_records()
        with self.assertRaisesRegex(ValueError, "coordinates/class"):
            verify_context_crops(self.output, self.dataset, self.plan)

    def test_validation_parent_is_refused(self):
        self.records[0]["source_id"] = "val_000"
        self.save_records()
        with self.assertRaisesRegex(ValueError, "Train-only"):
            verify_context_crops(self.output, self.dataset, self.plan)

    def test_dropped_original_is_refused(self):
        path = self.output / "train.txt"
        path.write_text("\n".join(path.read_text(encoding="utf-8").splitlines()[1:]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "all originals"):
            verify_context_crops(self.output, self.dataset, self.plan)

    def test_parent_changes_are_refused(self):
        label = self.dataset / self.records[0]["source_label"]
        label.write_text("1 0.5 0.5 0.033333 0.033333\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source bytes changed"):
            verify_context_crops(self.output, self.dataset, self.plan)


if __name__ == "__main__":
    unittest.main()
