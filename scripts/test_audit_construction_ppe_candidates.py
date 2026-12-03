"""Independent intake checks; synthetic fixtures never enter a real dataset."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image


SCRIPT = Path(__file__).with_name("audit_construction_ppe_candidates.py")
SPEC = importlib.util.spec_from_file_location("ppe_audit", SCRIPT)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source"
        for split in ("train", "val", "test"):
            (self.source / "images" / split).mkdir(parents=True)
            (self.source / "labels" / split).mkdir(parents=True)
        self.yaml = self.source / "data.yaml"
        self.yaml.write_text("names:\n  0: helmet\n  6: Person\n  7: no_helmet\n  2: vest\n", encoding="utf-8")
        (self.source / "download.json").write_text(json.dumps({
            "url": "https://example.org/source.zip", "source": "https://example.org/source",
            "license_documentation": "Review source terms",
        }), encoding="utf-8")
        self.existing = self.root / "existing.png"
        Image.new("RGB", (60, 40), (201, 10, 5)).save(self.existing)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps([{"image": str(self.existing)}]), encoding="utf-8")
        self.output = self.root / "output"

    def pair(self, name="one", label="0 0.5 0.5 0.2 0.2\n", split="train", color=(10, 30, 50)):
        image = self.source / "images" / split / f"{name}.png"
        Image.new("RGB", (100, 80), color).save(image)
        path = self.source / "labels" / split / f"{name}.txt"
        path.write_text(label, encoding="utf-8")
        return image, path

    def run_audit(self):
        result = subprocess.run([
            sys.executable, str(SCRIPT), "--source", str(self.source),
            "--existing-manifest", str(self.manifest), "--output", str(self.output),
        ], capture_output=True, text=True)
        return result

    def payload(self, name):
        return json.loads((self.output / name).read_text(encoding="utf-8"))

    def test_exact_class_mapping_and_source_split(self):
        self.pair(label="0 0.25 0.25 0.2 0.2\n7 0.75 0.75 0.2 0.2\n6 0.5 0.5 0.9 0.9\n2 0.5 0.5 0.3 0.3\n", split="val")
        result = self.run_audit()
        self.assertEqual(result.returncode, 0, result.stderr)
        record = self.payload("candidates.json")[0]
        self.assertEqual([b["class_id"] for b in record["mapped_boxes"]], [0, 1])
        self.assertEqual(record["source_split"], "val")
        self.assertIsNone(record["project_split"])
        self.assertTrue(record["pending_visual_review"])
        self.assertEqual(self.payload("summary.json")["status"], "NOT_READY_FOR_TRAINING")

    def test_unrelated_classes_are_not_heads(self):
        self.pair(label="6 0.5 0.5 0.8 0.8\n2 0.5 0.5 0.2 0.2\n")
        self.assertEqual(self.run_audit().returncode, 0)
        self.assertEqual(self.payload("candidates.json"), [])
        self.assertEqual(len(self.payload("rejected.json")), 1)

    def test_invalid_boxes_fail_closed(self):
        for text in ("0 nan .5 .2 .2", "0 .5 .5 0 .2", "0 .95 .5 .2 .2", "11 .5 .5 .2 .2", "0 .5 .5 .2", "0.0 .5 .5 .2 .2"):
            with self.subTest(text=text):
                _, label = self.pair(label=text)
                self.assertFalse(AUDIT.validate_and_map_label(label, {0, 2, 6, 7})[0])

    def test_empty_labels_are_not_certified_background(self):
        self.pair(label="\n")
        self.assertEqual(self.run_audit().returncode, 0)
        self.assertEqual(self.payload("candidates.json"), [])

    def test_orphan_files_recorded(self):
        self.pair()[1].unlink()
        (self.source / "labels" / "test" / "orphan.txt").write_text("0 .5 .5 .2 .2", encoding="utf-8")
        self.assertEqual(self.run_audit().returncode, 0)
        self.assertEqual(len(self.payload("rejected.json")), 2)

    def test_existing_and_candidate_rgb_duplicates(self):
        Image.new("RGB", (100, 80), (10, 30, 50)).save(self.existing)
        self.pair("existing_copy")
        self.pair("unique", color=(200, 40, 30))
        self.pair("copy", split="test", color=(200, 40, 30))
        self.assertEqual(self.run_audit().returncode, 0)
        self.assertEqual(len(self.payload("candidates.json")), 1)
        self.assertEqual(len(self.payload("rejected.json")), 2)

    def test_missing_manifest_image_aborts_before_output(self):
        self.existing.unlink()
        self.assertNotEqual(self.run_audit().returncode, 0)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_preserved(self):
        self.output.mkdir()
        marker = self.output / "keep.txt"
        marker.write_text("untouched", encoding="utf-8")
        self.assertNotEqual(self.run_audit().returncode, 0)
        self.assertEqual(marker.read_text(encoding="utf-8"), "untouched")

    def test_missing_yaml_aborts(self):
        self.yaml.unlink()
        self.pair()
        self.assertNotEqual(self.run_audit().returncode, 0)
        self.assertFalse(self.output.exists())

    def test_reordered_class_map_is_not_silently_remapped(self):
        self.yaml.write_text("names:\n  0: Person\n  7: helmet\n", encoding="utf-8")
        self.pair()
        self.assertNotEqual(self.run_audit().returncode, 0)
        self.assertFalse(self.output.exists())

    def test_duplicate_yaml_keys_and_fractional_ids_are_rejected(self):
        for names in ("  0: Person\n  0: helmet\n  7: no_helmet\n",
                      "  0: helmet\n  7: no_helmet\n  1.5: vest\n"):
            with self.subTest(names=names):
                self.yaml.write_text("names:\n" + names, encoding="utf-8")
                with self.assertRaises(ValueError):
                    AUDIT.load_yaml_classes(self.yaml)

    def test_non_record_manifest_entry_aborts(self):
        self.manifest.write_text('[null]', encoding="utf-8")
        self.pair()
        self.assertNotEqual(self.run_audit().returncode, 0)
        self.assertFalse(self.output.exists())

    def test_ambiguous_image_stem_aborts(self):
        image, _ = self.pair()
        Image.open(image).save(image.with_suffix(".jpg"))
        self.assertNotEqual(self.run_audit().returncode, 0)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
