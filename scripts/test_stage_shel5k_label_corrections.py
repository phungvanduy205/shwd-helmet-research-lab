import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from stage_shel5k_label_corrections import stage_correction


class StageCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.image_sha = "a" * 64
        self.label_sha = "b" * 64
        self.original = "0 0.20 0.30 0.10 0.10\n"

    def add(self, cls=0, box=(20, 20, 40, 40), source_class="helmet"):
        return [{
            "class_id": cls,
            "source_class": source_class,
            "source_xyxy": list(box),
            "image_width": 100,
            "image_height": 100,
            "reason": "explicit reviewed correction",
        }]

    def test_valid_helmet_addition_preserves_original(self):
        with tempfile.TemporaryDirectory() as td:
            payload = stage_correction("sample", self.image_sha, self.label_sha, self.original, self.add(), Path(td))
            text = (Path(td) / "sample.txt").read_text(encoding="utf-8")
            self.assertTrue(text.startswith(self.original))
            self.assertEqual(payload["original_box_count"], 1)
            self.assertEqual(payload["corrected_box_count"], 2)
            self.assertFalse(payload["automatic_acceptance"])
            self.assertEqual(payload["decision"], "pending_review")

    def test_valid_person_addition(self):
        with tempfile.TemporaryDirectory() as td:
            payload = stage_correction("sample", self.image_sha, self.label_sha, self.original, self.add(1, (50, 50, 60, 70), "face"), Path(td))
            self.assertEqual(payload["additions"][0]["class_id"], 1)

    def test_duplicate_and_high_iou_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                stage_correction("sample", self.image_sha, self.label_sha, "", self.add(0, (20, 20, 40, 40)) * 2, Path(td))
            with self.assertRaises(ValueError):
                stage_correction("sample", self.image_sha, self.label_sha, self.original, self.add(0, (15.1, 25.1, 24.9, 34.9)), Path(td))

    def test_out_of_bounds_rejected_and_no_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                stage_correction("sample", self.image_sha, self.label_sha, self.original, self.add(0, (-1, 20, 10, 30)), Path(td))
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_output_collision_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            stage_correction("sample", self.image_sha, self.label_sha, self.original, self.add(), Path(td))
            with self.assertRaises(FileExistsError):
                stage_correction("sample", self.image_sha, self.label_sha, self.original, self.add(1, (50, 50, 60, 70), "face"), Path(td))


if __name__ == "__main__":
    unittest.main()
