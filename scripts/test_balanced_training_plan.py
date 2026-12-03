from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.balanced_training_plan import build_plan
from scripts.train_balanced_v11 import clean_rates, recipe, verify_loaded_paths, ROOT


class BalancedPlanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "dataset"
        for split in ("train", "val", "test"):
            (self.data / "images" / split).mkdir(parents=True)
            (self.data / "labels" / split).mkdir(parents=True)
        rows = []
        for split, count in (("train", 3), ("val", 1), ("test", 1)):
            for index in range(count):
                ident = f"{split}_{index:02d}"
                image = self.data / "images" / split / f"{ident}.jpg"
                label = self.data / "labels" / split / f"{ident}.txt"
                image.write_bytes((ident + "-image").encode())
                text = "0 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.1 0.1\n" if split == "train" and index == 0 else "1 0.5 0.5 0.1 0.1\n"
                label.write_text(text, encoding="utf-8")
                rows.append({"id": ident, "split": split, "image": f"images/{split}/{ident}.jpg", "label": f"labels/{split}/{ident}.txt",
                             "sha256": hashlib.sha256(image.read_bytes()).hexdigest(), "label_sha256": hashlib.sha256(label.read_bytes()).hexdigest(),
                             "width": 100, "height": 100, "class_counts": {"0": 1 if text.startswith("0 ") else 0, "1": 1}})
        (self.data / "data.yaml").write_text("path: .\n", encoding="utf-8")
        (self.data / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
        self.weights = self.root / "runs" / "yolov8n_demo" / "weights" / "best.pt"
        self.weights.parent.mkdir(parents=True)
        self.weights.write_bytes(b"weights")
        metadata = {"completed": True, "model": "yolov8", "variant": "n", "datasetRoot": str(self.data),
                    "datasetManifestSha256": hashlib.sha256((self.data / "manifest.json").read_bytes()).hexdigest(), "split": "train",
                    "trainingSettings": {"data": str(self.data / "data.yaml")}}
        (self.weights.parent.parent / "shwd-run.json").write_text(json.dumps(metadata), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _plan(self):
        return build_plan(self.data, self.weights, "yolov8", expected_counts={"train": 3, "val": 1, "test": 1})

    def _change(self, mutate):
        manifest = self.data / "manifest.json"
        rows = json.loads(manifest.read_text())
        mutate(rows)
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        path = self.weights.parent.parent / "shwd-run.json"
        value = json.loads(path.read_text())
        value["datasetManifestSha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_plan_does_not_mutate_and_is_reproducible(self):
        before = {str(p): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(self._plan(), self._plan())
        after = {str(p): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_no_evaluation_images_in_training(self):
        paths = self._plan()["sampledTrainPaths"]
        self.assertTrue(all("/images/train/" in p for p in paths))
        self.assertEqual(self._plan()["originalClassCounts"], {"0": 1, "1": 3})
        self.assertEqual(self._plan()["sampledClassCounts"], {"0": 2, "1": 4})

    def test_mismatched_split_path(self):
        self._change(lambda rows: rows[0].update(split="val"))
        with self.assertRaisesRegex(ValueError, "declared split"):
            self._plan()

    def test_duplicate_id(self):
        self._change(lambda rows: rows[1].update(id=rows[0]["id"]))
        with self.assertRaises(ValueError):
            self._plan()

    def test_split_group_overlap(self):
        def change(rows):
            rows[0]["group"] = rows[-1]["group"] = "same-scene"
        self._change(change)
        with self.assertRaisesRegex(ValueError, "Group crosses"):
            self._plan()

    def test_split_rgb_overlap(self):
        def change(rows):
            rows[0]["rgb_hash"] = rows[-1]["rgb_hash"] = "a" * 64
        self._change(change)
        with self.assertRaisesRegex(ValueError, "RGB hash crosses"):
            self._plan()

    def test_split_byte_overlap(self):
        def change(rows):
            data = (self.data / rows[0]["image"]).read_bytes()
            (self.data / rows[-1]["image"]).write_bytes(data)
            rows[-1]["sha256"] = hashlib.sha256(data).hexdigest()
        self._change(change)
        with self.assertRaisesRegex(ValueError, "bytes cross"):
            self._plan()

    def test_bad_lineage(self):
        path = self.weights.parent.parent / "shwd-run.json"
        original = json.loads(path.read_text())
        for field, value in (("resume", True), ("sourceWeights", "previous.pt"), ("resumeEvents", [{}]),
                             ("completed", False), ("variant", "s"), ("model", "yolo11"),
                             ("datasetManifestSha256", "f" * 64), ("datasetRoot", str(self.root))):
            with self.subTest(field=field):
                path.write_text(json.dumps({**original, field: value}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self._plan()
        path.write_text(json.dumps(original), encoding="utf-8")

    def test_wrong_counts(self):
        with self.assertRaises(ValueError):
            build_plan(self.data, self.weights, "yolov8", expected_counts={"train": 4, "val": 1, "test": 1})

    def test_invalid_training_classes_and_boxes(self):
        for bad in ("0.5 .5 .5 .1 .1", "2 .5 .5 .1 .1", "0 nan .5 .1 .1", "0 .99 .5 .2 .1", "0 .5 .5 -.2 .1"):
            with self.subTest(label=bad):
                label = self.data / "labels/train/train_00.txt"
                label.write_text(bad, encoding="utf-8")
                self._change(lambda rows: rows[0].update(label_sha256=hashlib.sha256(label.read_bytes()).hexdigest()))
                with self.assertRaises(ValueError):
                    self._plan()

    def test_wrong_class_counts(self):
        self._change(lambda rows: rows[0].update(class_counts={"0": 2, "1": 1}))
        with self.assertRaises(ValueError):
            self._plan()

    def test_training_recipe_is_a_bounded_finetune(self):
        settings = recipe(3, 4, 960, 2, "0")
        self.assertEqual(settings["epochs"], 3)
        self.assertEqual(settings["imgsz"], 960)
        self.assertEqual(settings["mosaic"], 0)
        self.assertEqual(settings["copy_paste"], 0)
        self.assertLess(settings["lr0"], 0.001)
        self.assertTrue(settings["amp"])

    def test_actual_loader_must_preserve_intentional_repeats(self):
        paths = [str(self.data / "images/train/train_00.jpg")] * 2
        val = [str(ROOT / f"datasets/shwd_reviewed_v11/images/val/{i}.jpg") for i in range(1500)]
        trainer = SimpleNamespace(train_loader=SimpleNamespace(dataset=SimpleNamespace(im_files=paths)),
                                  test_loader=SimpleNamespace(dataset=SimpleNamespace(im_files=val)))
        verify_loaded_paths(trainer, paths)
        with self.assertRaises(RuntimeError):
            verify_loaded_paths(trainer, paths[:1])
        trainer.test_loader.dataset.im_files[-1] = paths[0]
        with self.assertRaises(RuntimeError):
            verify_loaded_paths(trainer, paths)

    def test_unknown_validation_cannot_select_checkpoint(self):
        with patch("scripts.epoch_telemetry._extract_per_class_metrics", return_value={"hat": None, "person": None}):
            with self.assertRaises(RuntimeError):
                clean_rates(object())

    def test_deterministic_hat_repeat(self):
        plan = build_plan(self.data, self.weights, "yolov8", expected_counts={"train": 3, "val": 1, "test": 1})
        self.assertEqual(plan["trainRowCount"], 3)
        self.assertEqual(plan["oversampledTrainRowCount"], 4)
        self.assertEqual(plan["repeatedImageCount"], 1)
        self.assertEqual(plan["sampledTrainPaths"].count(plan["baseTrainPaths"][0]), 2)
        self.assertEqual(plan["sampledTrainPaths"][2:], plan["baseTrainPaths"][1:])

    def test_wrong_model_and_hash_are_rejected(self):
        with self.assertRaises(ValueError):
            build_plan(self.data, self.weights, "yolo11", expected_counts={"train": 3, "val": 1, "test": 1})
        manifest = self.data / "manifest.json"
        rows = json.loads(manifest.read_text())
        rows[0]["sha256"] = "0" * 64
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        with self.assertRaises(ValueError):
            build_plan(self.data, self.weights, "yolov8", expected_counts={"train": 3, "val": 1, "test": 1})

    def test_invalid_box_is_rejected(self):
        label = self.data / "labels" / "train" / "train_00.txt"
        label.write_text("0 0.5 0.5 0 0.2\n1 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        rows = json.loads((self.data / "manifest.json").read_text())
        rows[0]["label_sha256"] = hashlib.sha256(label.read_bytes()).hexdigest()
        (self.data / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
        metadata = self.weights.parent.parent / "shwd-run.json"
        value = json.loads(metadata.read_text())
        value["datasetManifestSha256"] = hashlib.sha256((self.data / "manifest.json").read_bytes()).hexdigest()
        metadata.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaises(ValueError):
            build_plan(self.data, self.weights, "yolov8", expected_counts={"train": 3, "val": 1, "test": 1})

    def _create_candidate_dataset(self) -> tuple[Path, str, str]:
        candidate = self.root / "candidate_dataset"
        shutil.copytree(self.data, candidate)
        img_file = candidate / "images" / "train" / "train_00.jpg"
        img_file.write_bytes(b"candidate-image-bytes-different")
        cand_img_sha = hashlib.sha256(img_file.read_bytes()).hexdigest()

        manifest_path = candidate / "manifest.json"
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows[0]["sha256"] = cand_img_sha
        manifest_path.write_text(json.dumps(rows), encoding="utf-8")

        cand_manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        source_manifest_sha = hashlib.sha256((self.data / "manifest.json").read_bytes()).hexdigest()
        return candidate, cand_manifest_sha, source_manifest_sha

    def test_default_behavior_without_source_dataset_unchanged(self):
        plan = self._plan()
        self.assertEqual(plan["datasetRoot"], str(self.data))
        self.assertEqual(plan["sourceDatasetRoot"], str(self.data))
        self.assertEqual(plan["datasetManifestSha256"], plan["sourceDatasetManifestSha256"])

    def test_validated_candidate_with_original_baseline_checkpoint_succeeds(self):
        candidate, cand_sha, source_sha = self._create_candidate_dataset()
        mock_lineage = {
            "datasetRoot": str(candidate),
            "baselineRoot": str(self.data),
            "isBaseline": False,
            "baselineManifestSha256": source_sha,
            "candidateManifestSha256": cand_sha,
        }
        with patch("scripts.training_dataset_revision.validate_training_dataset", return_value=mock_lineage) as mock_val:
            plan = build_plan(
                candidate,
                self.weights,
                "yolov8",
                expected_counts={"train": 3, "val": 1, "test": 1},
                source_dataset=self.data,
            )
            mock_val.assert_called_once_with(candidate, self.data)
            self.assertEqual(plan["datasetRoot"], str(candidate))
            self.assertEqual(plan["datasetManifestSha256"], cand_sha)
            self.assertEqual(plan["sourceDatasetRoot"], str(self.data))
            self.assertEqual(plan["sourceDatasetManifestSha256"], source_sha)
            self.assertNotEqual(plan["datasetRoot"], plan["sourceDatasetRoot"])
            self.assertNotEqual(plan["datasetManifestSha256"], plan["sourceDatasetManifestSha256"])

    def test_candidate_without_explicit_source_dataset_rejected(self):
        candidate, cand_sha, source_sha = self._create_candidate_dataset()
        self.assertNotEqual(cand_sha, source_sha)
        with self.assertRaisesRegex(ValueError, "Source checkpoint is not trained on the current frozen dataset"):
            build_plan(
                candidate,
                self.weights,
                "yolov8",
                expected_counts={"train": 3, "val": 1, "test": 1},
            )

    def test_validator_rejection_propagated(self):
        candidate, _, _ = self._create_candidate_dataset()
        with patch("scripts.training_dataset_revision.validate_training_dataset", side_effect=ValueError("Revision validation failed: unlisted mutation")):
            with self.assertRaisesRegex(ValueError, "Revision validation failed: unlisted mutation"):
                build_plan(
                    candidate,
                    self.weights,
                    "yolov8",
                    expected_counts={"train": 3, "val": 1, "test": 1},
                    source_dataset=self.data,
                )

    def test_forged_returned_lineage_sha_rejected(self):
        candidate, cand_sha, source_sha = self._create_candidate_dataset()
        forged_cand = {
            "isBaseline": False,
            "baselineManifestSha256": source_sha,
            "candidateManifestSha256": "0" * 64,
        }
        with patch("scripts.training_dataset_revision.validate_training_dataset", return_value=forged_cand):
            with self.assertRaisesRegex(ValueError, "Candidate manifest SHA does not match lineage validation"):
                build_plan(
                    candidate,
                    self.weights,
                    "yolov8",
                    expected_counts={"train": 3, "val": 1, "test": 1},
                    source_dataset=self.data,
                )
        forged_source = {
            "isBaseline": False,
            "baselineManifestSha256": "0" * 64,
            "candidateManifestSha256": cand_sha,
        }
        with patch("scripts.training_dataset_revision.validate_training_dataset", return_value=forged_source):
            with self.assertRaisesRegex(ValueError, "Source dataset manifest SHA does not match lineage validation"):
                build_plan(
                    candidate,
                    self.weights,
                    "yolov8",
                    expected_counts={"train": 3, "val": 1, "test": 1},
                    source_dataset=self.data,
                )

    def test_source_checkpoint_with_wrong_source_metadata_rejected(self):
        candidate, _, _ = self._create_candidate_dataset()
        metadata_path = self.weights.parent.parent / "shwd-run.json"
        original_meta = json.loads(metadata_path.read_text(encoding="utf-8"))

        cases = (
            ("datasetManifestSha256", "f" * 64, "Source checkpoint is not trained on the current frozen dataset"),
            ("datasetRoot", str(self.root / "wrong_root"), "Source checkpoint dataset lineage is not current"),
            ("model", "yolo11", "Source checkpoint metadata is incomplete or has the wrong model"),
        )
        for field, bad_val, err_pattern in cases:
            with self.subTest(field=field):
                metadata_path.write_text(json.dumps({**original_meta, field: bad_val}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, err_pattern):
                    build_plan(
                        candidate,
                        self.weights,
                        "yolov8",
                        expected_counts={"train": 3, "val": 1, "test": 1},
                        source_dataset=self.data,
                    )

        with self.subTest(field="trainingSettings.data"):
            bad_settings = {**original_meta, "trainingSettings": {"data": str(self.root / "wrong_data.yaml")}}
            metadata_path.write_text(json.dumps(bad_settings), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Source checkpoint data.yaml lineage is not current"):
                build_plan(
                    candidate,
                    self.weights,
                    "yolov8",
                    expected_counts={"train": 3, "val": 1, "test": 1},
                    source_dataset=self.data,
                )

        metadata_path.write_text(json.dumps(original_meta), encoding="utf-8")

    def test_runner_passes_baseline_source_into_build_plan(self):
        from scripts.train_balanced_v11 import main as train_main

        mock_active = {
            "models": {
                "yolov8": {"weights": "weights/yolov8n.pt", "sha256": "a" * 64},
                "yolo11": {"weights": "weights/yolo11n.pt", "sha256": "b" * 64},
            }
        }
        fake_plan = {
            "sourceWeightsSha256": "a" * 64,
            "datasetRoot": str(self.data),
            "datasetManifestSha256": "c" * 64,
            "sourceDatasetRoot": str(self.data),
            "sourceDatasetManifestSha256": "c" * 64,
            "baseTrainPaths": [],
            "sampledTrainPaths": [],
        }

        with patch("scripts.training_dataset_revision.validate_training_dataset", return_value={"isBaseline": True}), \
             patch("pathlib.Path.read_text", return_value=json.dumps(mock_active)), \
             patch("scripts.balanced_training_plan.sha256_file", side_effect=lambda path: ("b" if Path(path).name == "yolo11n.pt" else "a") * 64), \
             patch("pathlib.Path.is_relative_to", return_value=True), \
             patch("pathlib.Path.is_file", return_value=True), \
             patch("pathlib.Path.exists", return_value=False), \
             patch("scripts.balanced_training_plan.build_plan", return_value=fake_plan) as mock_build:
            train_main(["--name", "dryrun_wiring_test", "--models", "yolov8", "--dry-run"])
            mock_build.assert_called_once()
            _, kwargs = mock_build.call_args
            self.assertIn("source_dataset", kwargs)
            self.assertEqual(kwargs["source_dataset"], (ROOT / "datasets/shwd_reviewed_v11").resolve())


if __name__ == "__main__":
    unittest.main()
