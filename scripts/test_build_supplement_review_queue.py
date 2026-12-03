"""Behavior checks for a review-only intake queue, using temporary images."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

SCRIPT = Path(__file__).with_name("build_supplement_review_queue.py")
SPEC = importlib.util.spec_from_file_location("review_queue", SCRIPT)
QUEUE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QUEUE)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.existing = self.image("existing.png", 191)
        self.manifest = self.write_json("manifest.json", [{"id": "existing", "image": "existing.png", "split": "test"}])
        self.output = self.root / "output"

    def image(self, name, seed):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.random.default_rng(seed).integers(0, 255, (80, 100, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(path)
        return path

    def write_json(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def candidate(self, cid, path):
        return {"id": cid, "image_path": str(path), "source_page": "https://example.org/source",
                "mapped_boxes": [{"class_id": 0, "bbox": [.5, .5, .2, .2]}]}

    def build(self, rows):
        catalog = self.write_json("catalog.json", rows)
        return QUEUE.build_review_queue([catalog], self.manifest, self.output, threshold=8)

    def test_pending_state_contact_index_and_source_immutability(self):
        image = self.image("new.png", 1)
        before = self.manifest.read_bytes(), image.read_bytes()
        summary = self.build([self.candidate("new", image)])
        self.assertEqual(summary["counts"]["queue_representatives"], 1)
        record = json.loads((self.output / "queue.json").read_text())[0]
        self.assertIsNone(record["project_split"])
        self.assertFalse(record["accepted"])
        self.assertEqual(record["annotation_review"], "PENDING")
        self.assertFalse(record["scene_independence_asserted"])
        index = json.loads((self.output / "contact-sheet-index.json").read_text())
        self.assertEqual(sum(not row["is_empty"] for row in index["entries"]), 1)
        self.assertEqual((self.manifest.read_bytes(), image.read_bytes()), before)

    def test_exact_and_mirrored_existing_are_held(self):
        mirrored = self.root / "mirror.png"
        with Image.open(self.existing) as source:
            ImageOps.mirror(source).save(mirrored)
        summary = self.build([self.candidate("exact", self.existing), self.candidate("mirror", mirrored)])
        self.assertEqual(summary["counts"]["queue_representatives"], 0)
        held = json.loads((self.output / "held.json").read_text())
        self.assertEqual(len(held), 2)
        self.assertTrue(all(r["matched_existing_split"] == "test" for r in held))

    def test_stale_image_hash_aborts_without_output(self):
        row = self.candidate("new", self.image("new.png", 1))
        row["file_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.build([row])
        self.assertFalse(self.output.exists())

    def test_existing_output_not_overwritten(self):
        self.output.mkdir()
        marker = self.output / "keep.txt"
        marker.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.build([])
        self.assertEqual(marker.read_text(), "keep")

    def test_duplicate_ids_and_nonrecords_fail(self):
        row = self.candidate("new", self.image("new.png", 1))
        for rows in ([row, row], [None]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.build(rows)
        self.assertFalse(self.output.exists())

    def test_mapped_boxes_do_not_require_reading_raw_label(self):
        row = self.candidate("new", self.image("new.png", 1))
        row["label_path"] = str(self.root / "missing-label.txt")
        self.assertEqual(self.build([row])["counts"]["queue_representatives"], 1)

    def test_fractional_classes_and_bad_coordinates_rejected(self):
        for cls in (.5, 1.2, True, "0.0", 2):
            with self.subTest(cls=cls), self.assertRaises(ValueError):
                QUEUE.parse_box_class(cls)
        for bbox in ((float("nan"), .5, .2, .2), (.5, .5, 0, .2), (.99, .5, .2, .2)):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                QUEUE.validate_box_coords(*bbox)

    def test_same_catalog_filenames_keep_separate_source_counts(self):
        cat_a = self.write_json("a/candidates.json", [self.candidate("a", self.image("a.png", 1))])
        cat_b = self.write_json("b/candidates.json", [self.candidate("b", self.image("b.png", 2))])
        summary = QUEUE.build_review_queue([cat_a, cat_b], self.manifest, self.output)
        self.assertEqual(len(summary["source_counts"]), 2)
        self.assertEqual(sorted(row["total_candidates"] for row in summary["source_counts"].values()), [1, 1])

    def test_clustering_is_transitive(self):
        catalog = self.write_json("catalog.json", [])
        candidates = []
        for index, phash in enumerate((0, (1 << 8) - 1, (1 << 16) - 1)):
            row = self.candidate(str(index), self.existing)
            row.update({"file_sha256": str(index), "rgb_hash": str(index), "phash": phash,
                        "phash_mirror": phash, "mapped_class_counts": {"0": 1, "1": 0},
                        "total_mapped_boxes": 1, "source_catalog": catalog.name,
                        "source_catalog_path": str(catalog.resolve()), "width": 100, "height": 80})
            candidates.append(row)
        existing = [{"id": "existing", "split": "test", "sha256": "old", "rgb_hash": "old",
                     "phash": (1 << 63) - 1, "phash_mirror": (1 << 63) - 1}]
        with patch.object(QUEUE, "load_and_verify_catalogs", return_value=candidates), \
             patch.object(QUEUE, "load_and_verify_existing_manifest", return_value=existing), \
             patch.object(QUEUE, "generate_contact_sheets", return_value=([], 0)):
            summary = QUEUE.build_review_queue([catalog], self.manifest, self.output)
        self.assertEqual(summary["counts"]["queue_representatives"], 1)
        held = json.loads((self.output / "held.json").read_text())
        self.assertEqual([r["representative_id"] for r in held], ["0", "0"])
        self.assertEqual(held[1]["hold_reason"], "transitive_cluster_candidate")


if __name__ == "__main__":
    unittest.main(verbosity=2)
