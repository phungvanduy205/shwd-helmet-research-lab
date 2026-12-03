import json
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate_smallhead_pilot_val import check_completed_run, resolve_val_catalog
from scripts.render_smallhead_expansion_review import sha


class PilotValTests(unittest.TestCase):
    def make_val_fixture(self, root):
        dataset = root / "pilot"
        image = root / "source/images/test/001009.JPG"
        label = root / "source/labels/test/001009.txt"
        image.parent.mkdir(parents=True)
        label.parent.mkdir(parents=True)
        dataset.mkdir()
        image.write_bytes(b"immutable image fixture")
        label.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        row = {"id": "001009", "split": "val", "image": "images/val/001009.jpg",
               "label": "labels/val/001009.txt", "source_image": str(image),
               "source_label": str(label), "sha256": sha(image), "label_sha256": sha(label)}
        return dataset, image, label, row

    def test_source_path_resolves_uppercase_extension_without_mutating_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset, image, label, row = self.make_val_fixture(Path(folder))
            resolved = resolve_val_catalog([row], dataset, [image])
            self.assertEqual(resolved[0]["image"], str(image))
            self.assertEqual(resolved[0]["label"], str(label))
            self.assertEqual(row["image"], "images/val/001009.jpg")

    def test_same_named_unrelated_path_is_rejected_even_with_matching_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, image, _, row = self.make_val_fixture(root)
            unrelated = root / image.name
            unrelated.write_bytes(image.read_bytes())
            with self.assertRaises(ValueError):
                resolve_val_catalog([row], dataset, [unrelated])

    def test_rows_without_source_path_can_match_frozen_bytes_at_relocated_path(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset, image, label, row = self.make_val_fixture(Path(folder))
            relocated = Path(folder) / "frozen/images/val/001009.jpg"
            relocated.parent.mkdir(parents=True)
            relocated.write_bytes(image.read_bytes())
            relocated_label = Path(folder) / "frozen/labels/val/001009.txt"
            relocated_label.parent.mkdir(parents=True)
            relocated_label.write_bytes(label.read_bytes())
            row = {k: v for k, v in row.items() if k not in ("source_image", "source_label")}
            resolved = resolve_val_catalog([row], dataset, [relocated])
            self.assertEqual(resolved[0]["image"], str(relocated))
            self.assertEqual(resolved[0]["label"], str(relocated_label))

    def test_altered_source_image_or_label_is_rejected(self):
        for changed in ("image", "label"):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as folder:
                dataset, image, label, row = self.make_val_fixture(Path(folder))
                (image if changed == "image" else label).write_bytes(b"altered")
                with self.assertRaises(ValueError):
                    resolve_val_catalog([row], dataset, [image])

    def test_two_manifest_rows_cannot_consume_one_source_path(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset, image, _, row = self.make_val_fixture(Path(folder))
            other = image.with_name("unused.JPG")
            other.write_bytes(image.read_bytes())
            second = dict(row, id="second", image="images/val/alias.jpg")
            with self.assertRaises(ValueError):
                resolve_val_catalog([row, second], dataset, [image, other])

    def test_duplicate_pathlist_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset, image, _, row = self.make_val_fixture(Path(folder))
            with self.assertRaises(ValueError):
                resolve_val_catalog([row, dict(row, id="second")], dataset, [image, image])

    def test_completion_and_exact_training_catalog_are_required(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, run = root/"dataset", root/"run"
            dataset.mkdir(); run.mkdir(); (run/"weights").mkdir()
            (dataset/"manifest.json").write_text("[]", encoding="utf-8")
            (run/"weights/best.pt").write_bytes(b"fixture")
            config = {"completed": False, "datasetManifestSha256": sha(dataset/"manifest.json"),
                      "imgsz": 960, "model": "yolo11"}
            path = run/"shwd-run.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "completed"):
                check_completed_run(run, dataset)
            config["completed"] = True
            path.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(check_completed_run(run, dataset)[1], run/"weights/best.pt")
            (dataset/"manifest.json").write_text("[{}]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "catalog"):
                check_completed_run(run, dataset)

    def test_incompatible_resolution_is_not_compared(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, run = root/"dataset", root/"run"
            dataset.mkdir(); run.mkdir()
            (dataset/"manifest.json").write_text("[]", encoding="utf-8")
            (run/"shwd-run.json").write_text(json.dumps({"completed": True,
                "datasetManifestSha256": sha(dataset/"manifest.json"), "imgsz": 640,
                "model": "yolo11"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "960px"):
                check_completed_run(run, dataset)


if __name__ == "__main__":
    unittest.main()
