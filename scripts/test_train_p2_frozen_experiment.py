import tempfile
from pathlib import Path
import unittest

from scripts import train_p2_frozen_experiment as runner


class P2FrozenExperimentTests(unittest.TestCase):
    def test_recipe_keeps_test_out_and_bounds_training(self):
        options = runner.training_options(Path("run/data.yaml"), Path("run"), epochs=30)
        self.assertEqual(options["split"], "val")
        self.assertEqual(options["epochs"], 30)
        self.assertEqual(options["imgsz"], 640)
        self.assertEqual(options["max_det"], 400)
        self.assertFalse(options["resume"])

    def test_catalog_rejects_overlapping_splits_before_training(self):
        rows = [{"id": "a", "split": "train", "image": "images/train/a.jpg", "label": "labels/train/a.txt", "sha256": "1", "label_sha256": "2"},
                {"id": "b", "split": "val", "image": "images/val/b.jpg", "label": "labels/val/b.txt", "sha256": "1", "label_sha256": "3"}]
        with self.assertRaises(ValueError):
            runner.validate_catalog(rows, Path("unused"), verify_files=False)

    def test_test_files_are_not_opened_during_catalog_verification(self):
        rows = [{"id": name, "split": split, "image": f"images/{split}/{name}.jpg",
                 "label": f"labels/{split}/{name}.txt", "sha256": name, "label_sha256": name}
                for name, split in (("a", "train"), ("b", "val"), ("c", "test"))]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            import hashlib
            for row in rows:
                if row["split"] == "test":
                    continue
                for key in ("image", "label"):
                    file = root / row[key]
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(row["id"].encode())
                row["sha256"] = row["label_sha256"] = hashlib.sha256(row["id"].encode()).hexdigest()
            info = runner.validate_catalog(rows, root)
        self.assertEqual(info["splitCounts"], {"train": 1, "val": 1, "test": 1})

    def test_invalid_run_name_and_existing_run_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("../x", "x/y", "x\\y", "bad name"):
                with self.assertRaises(ValueError):
                    runner.output_path(root, name)
            (root / "runs" / "exists").mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                runner.output_path(root, "exists")


if __name__ == "__main__":
    unittest.main()
