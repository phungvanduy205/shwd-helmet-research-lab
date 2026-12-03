"""Small isolated fixtures for the official split-first export and verifier."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.prepare_official_dataset import prepare
from scripts.verify_official_dataset import validate_label, verify


class OfficialDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / "source"
        self.dataset = self.base / "copy"
        self.source.mkdir()
        self.dataset.mkdir()
        self.rows = []
        for index, split in enumerate(("train", "val", "test")):
            image_rel, label_rel = f"images/{split}/{index}.png", f"labels/{split}/{index}.txt"
            image_path = self.source / image_rel
            label_path = self.source / label_rel
            image_path.parent.mkdir(parents=True)
            label_path.parent.mkdir(parents=True)
            Image.new("RGB", (12, 9), (index * 70, 10, 150)).save(image_path)
            label_path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            for kind, content in (("images", image_path.read_bytes()), ("labels", label_path.read_bytes())):
                target = self.dataset / split.title() / kind / (image_path.name if kind == "images" else label_path.name)
                target.parent.mkdir(parents=True)
                target.write_bytes(content)
            self.rows.append({
                "id": str(index), "split": split, "image": image_rel, "label": label_rel,
                "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "label_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
                "width": 12, "height": 9, "class_counts": {"0": 1, "1": 0},
            })
        manifest_bytes = json.dumps(self.rows).encode()
        for directory in (self.source, self.dataset):
            (directory / "manifest.json").write_bytes(manifest_bytes)
            (directory / "metadata.json").write_text("{}", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            prepare(self.dataset, self.source)

    def audit(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return verify(self.dataset, self.source, {"train": 1, "val": 1, "test": 1})

    def test_round_trip_preserves_bytes_and_splits(self):
        report = self.audit()
        self.assertEqual(report["status"], "PASS", report["errors"])
        self.assertEqual(report["imageAndLabelHashesChecked"], 6)
        self.assertEqual(json.loads((self.source / "manifest.json").read_text()), self.rows)
        self.assertNotIn("path:", (self.dataset / "data.yaml").read_text())

    def test_modified_copy_is_rejected(self):
        (self.dataset / "Train/labels/0.txt").write_text("1 0.5 0.5 0.2 0.2\n")
        self.assertEqual(self.audit()["status"], "FAIL")

    def test_missing_label_is_rejected(self):
        (self.dataset / "Val/labels/1.txt").unlink()
        self.assertEqual(self.audit()["status"], "FAIL")

    def test_orphan_label_is_rejected(self):
        (self.dataset / "Test/labels/extra.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        self.assertEqual(self.audit()["status"], "FAIL")

    def test_source_mutation_is_rejected(self):
        (self.source / "labels/train/0.txt").write_text("1 0.5 0.5 0.2 0.2\n")
        self.assertEqual(self.audit()["status"], "FAIL")

    def test_reprepare_refuses_to_overwrite(self):
        before = (self.dataset / "manifest.json").read_bytes()
        with self.assertRaises(ValueError):
            prepare(self.dataset, self.source)
        self.assertEqual((self.dataset / "manifest.json").read_bytes(), before)

    def test_source_cannot_be_destination(self):
        with self.assertRaises(ValueError):
            prepare(self.source, self.source)

    def test_invalid_geometry_and_classes(self):
        label = self.base / "invalid.txt"
        for row in ("0 nan 0.5 0.2 0.2", "2 0.5 0.5 0.2 0.2", "0 0 0 1 1", "0 0.5 0.5 0 0.2", "0 0.5"):
            with self.subTest(row=row):
                label.write_text(row)
                with self.assertRaises(ValueError):
                    validate_label(label)


if __name__ == "__main__":
    unittest.main()
