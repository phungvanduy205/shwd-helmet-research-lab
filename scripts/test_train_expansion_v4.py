"""Unit tests for train_expansion_v4 paired finetuning runner."""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train_expansion_v4 as runner


class TestTrainExpansionV4(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.dataset_dir = self.root / "dataset"
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

        self.valid_manifest = []
        for split in ('train', 'val', 'test'):
            for is_new in (False, True):
                stem = f'{split}_{is_new}'
                image, label = stem+'.jpg', stem+'.txt'
                (self.dataset_dir/image).write_bytes(stem.encode())
                (self.dataset_dir/label).write_bytes(b'0 .5 .5 .1 .1\n1 .2 .2 .1 .1\n')
                self.valid_manifest.append(dict(id=stem, split=split, is_new=is_new,
                    group=stem, image=image, label=label, class_counts={'0':1,'1':1},
                    sha256=runner.sha256_file(self.dataset_dir/image),
                    label_sha256=runner.sha256_file(self.dataset_dir/label)))
        self.valid_summary = {
            'splits': {'base':dict.fromkeys(('train','val','test'),1),
                       'new':dict.fromkeys(('train','val','test'),1),
                       'combined':dict.fromkeys(('train','val','test'),2)},
            'class_boxes': {'base':{'0':3,'1':3},'new':{'0':3,'1':3},'combined':{'0':6,'1':6}},
            'shortfall':0,'complete':True,
        }
        self._freeze()
        (self.dataset_dir / "data.yaml").write_text("names:\n  0: hat\n  1: person\n", encoding="utf-8")

        self.v8_weights = self.root / "v8_best.pt"
        self.v11_weights = self.root / "v11_best.pt"
        self.v8_weights.write_bytes(b"MOCK_YOLOV8_WEIGHTS_V4")
        self.v11_weights.write_bytes(b"MOCK_YOLO11_WEIGHTS_V4")

    def _freeze(self):
        (self.dataset_dir/'manifest.json').write_text(json.dumps(self.valid_manifest),encoding='utf-8')
        self.valid_summary['manifest_digest']=runner.sha256_file(self.dataset_dir/'manifest.json')
        (self.dataset_dir/'summary.json').write_text(json.dumps(self.valid_summary),encoding='utf-8')

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _make_args(self, **kwargs) -> argparse.Namespace:
        defaults = {
            "dataset": self.dataset_dir,
            "name": "test_exp",
            "epochs": 30,
            "device": "0",
            "batch": 8,
            "workers": 0,
            "threads": 4,
            "imgsz": 640,
            "v8_weights": self.v8_weights,
            "v11_weights": self.v11_weights,
            "dry_run": True,
            "runs_dir": self.runs_dir,
        }
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_invalid_split_counts_zero_or_negative(self) -> None:
        for bad_splits in [
            {"train": 0, "val": 20, "test": 20},
            {"train": 100, "val": -1, "test": 20},
            {"train": 100, "val": 20, "test": 0},
            {"train": 100, "val": 20},
        ]:
            summary = {**self.valid_summary, "splits": bad_splits}
            (self.dataset_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaises(ValueError):
                runner.validate_dataset(self.dataset_dir)

    def test_invalid_class_coverage(self) -> None:
        s0 = {**self.valid_summary, "classes": {"0": 0, "1": 50}}
        (self.dataset_dir / "summary.json").write_text(json.dumps(s0), encoding="utf-8")
        (self.dataset_dir / "manifest.json").write_text(json.dumps({"images": []}), encoding="utf-8")
        with self.assertRaises(ValueError):
            runner.validate_dataset(self.dataset_dir)

        s1 = {**self.valid_summary, "classes": {"0": 50, "1": 0}}
        (self.dataset_dir / "summary.json").write_text(json.dumps(s1), encoding="utf-8")
        with self.assertRaises(ValueError):
            runner.validate_dataset(self.dataset_dir)

    def test_target_shortfall_rejected(self) -> None:
        bad_summary = {**self.valid_summary, "shortfall": 5}
        (self.dataset_dir / "summary.json").write_text(json.dumps(bad_summary), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            runner.validate_dataset(self.dataset_dir)
        self.assertIn("target shortfall must be 0", str(ctx.exception))

    def test_target_shortfall_zero_accepted(self) -> None:
        good_summary = {**self.valid_summary, "shortfall": 0}
        (self.dataset_dir / "summary.json").write_text(json.dumps(good_summary), encoding="utf-8")
        meta = runner.validate_dataset(self.dataset_dir)
        self.assertIn("manifest_sha", meta)
        self.assertEqual(meta["split_counts"]["train"], 2)

    def test_malformed_dataset_rejected(self) -> None:
        (self.dataset_dir / "summary.json").unlink()
        with self.assertRaises(FileNotFoundError):
            runner.validate_dataset(self.dataset_dir)

        (self.dataset_dir / "summary.json").write_text(json.dumps(self.valid_summary), encoding="utf-8")
        (self.dataset_dir / "manifest.json").unlink()
        with self.assertRaises(FileNotFoundError):
            runner.validate_dataset(self.dataset_dir)

        (self.dataset_dir / "manifest.json").write_text("CORRUPTED NOT JSON", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            runner.validate_dataset(self.dataset_dir)

    def test_overwrite_refusal(self) -> None:
        v8_dir = self.runs_dir / "yolov8n_test_exp"
        v8_dir.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(FileExistsError):
            runner.check_planned_paths("test_exp", self.runs_dir)

        v8_dir.rmdir()
        v11_dir = self.runs_dir / "yolo11n_test_exp"
        v11_dir.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(FileExistsError):
            runner.check_planned_paths("test_exp", self.runs_dir)

        v11_dir.rmdir()
        status_file = self.runs_dir / "test_exp_status.json"
        status_file.write_text("{}", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            runner.check_planned_paths("test_exp", self.runs_dir)

    def test_dryrun_no_output_mutation(self) -> None:
        args = self._make_args()
        plan = runner.execute_dry_run(args, self.runs_dir)

        self.assertIn("datasetManifestSha", plan)
        self.assertIn("v8WeightsSha", plan)
        self.assertIn("v11WeightsSha", plan)
        self.assertEqual(plan["v8Run"], "yolov8n_test_exp")
        self.assertEqual(plan["v11Run"], "yolo11n_test_exp")

        self.assertEqual(list(self.runs_dir.iterdir()), [])
        self.assertEqual(self.v8_weights.read_bytes(), b"MOCK_YOLOV8_WEIGHTS_V4")
        self.assertEqual(self.v11_weights.read_bytes(), b"MOCK_YOLO11_WEIGHTS_V4")

    def test_torch_not_imported_at_top_level(self) -> None:
        tree = ast.parse(inspect.getsource(runner))
        for node in tree.body:
            if isinstance(node, ast.Import):
                self.assertFalse(any(a.name.split('.')[0] in ('torch','ultralytics') for a in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn((node.module or '').split('.')[0], ('torch','ultralytics'))

    def test_digest_and_file_tampering_rejected(self):
        (self.dataset_dir/'manifest.json').write_text('[]',encoding='utf-8')
        with self.assertRaises(ValueError): runner.validate_dataset(self.dataset_dir)
        self._freeze()
        (self.dataset_dir/self.valid_manifest[0]['label']).write_bytes(b'changed')
        with self.assertRaises(ValueError): runner.validate_dataset(self.dataset_dir)

    def test_new_split_class_coverage_and_scene_leakage(self):
        self.valid_manifest[1]['class_counts']['1']=0
        self._freeze()
        with self.assertRaises(ValueError): runner.validate_dataset(self.dataset_dir)
        self.valid_manifest[1]['class_counts']['1']=1
        self.valid_manifest[3]['group']=self.valid_manifest[1]['group']
        self._freeze()
        with self.assertRaises(ValueError): runner.validate_dataset(self.dataset_dir)

    def test_keepawake_does_not_swallow_body_error(self):
        with self.assertRaisesRegex(RuntimeError,'body failure'):
            with runner.windows_keepawake():
                raise RuntimeError('body failure')

    def test_sourcehash_identity(self) -> None:
        expected_v8_sha = hashlib.sha256(b"MOCK_YOLOV8_WEIGHTS_V4").hexdigest()
        expected_v11_sha = hashlib.sha256(b"MOCK_YOLO11_WEIGHTS_V4").hexdigest()
        hashes = runner.validate_source_weights(self.v8_weights, self.v11_weights)
        self.assertEqual(hashes["v8"], expected_v8_sha)
        self.assertEqual(hashes["v11"], expected_v11_sha)

        missing_v8 = self.root / "nonexistent.pt"
        with self.assertRaises(FileNotFoundError):
            runner.validate_source_weights(missing_v8, self.v11_weights)

    def test_config_same_across_models(self) -> None:
        data_yaml = self.dataset_dir / "data.yaml"
        v8_s = runner.get_training_settings(data_yaml, 30, 8, 640, "0", 0, "yolov8n_exp", self.runs_dir)
        v11_s = runner.get_training_settings(data_yaml, 30, 8, 640, "0", 0, "yolo11n_exp", self.runs_dir)

        for key, expected in [
            ("seed", 42),
            ("deterministic", True),
            ("optimizer", "AdamW"),
            ("lr0", 0.0002),
            ("lrf", 0.1),
            ("weight_decay", 0.0005),
            ("warmup_epochs", 2),
            ("patience", 10),
            ("close_mosaic", 5),
            ("mosaic", 0.3),
            ("mixup", 0.0),
            ("copy_paste", 0.0),
            ("fliplr", 0.5),
            ("imgsz", 640),
            ("cache", False),
            ("amp", False),
            ("save_period", 5),
        ]:
            self.assertEqual(v8_s[key], expected, f"Mismatch in v8 setting {key}")
            self.assertEqual(v11_s[key], expected, f"Mismatch in v11 setting {key}")
            self.assertEqual(v8_s[key], v11_s[key], f"v8 and v11 differ on {key}")

    def test_verify_ontology(self) -> None:
        runner.verify_ontology({0: "hat", 1: "person"}, self.v8_weights)
        runner.verify_ontology(["hat", "person"], self.v8_weights)
        with self.assertRaises(ValueError):
            runner.verify_ontology({0: "person", 1: "hat"}, self.v8_weights)
        with self.assertRaises(ValueError):
            runner.verify_ontology({0: "hat"}, self.v8_weights)

    def test_count_csv_epochs(self) -> None:
        csv_path = self.root / "results.csv"
        self.assertEqual(runner.count_csv_epochs(csv_path), 0)
        csv_path.write_text("epoch,train_loss,val_loss\n", encoding="utf-8")
        self.assertEqual(runner.count_csv_epochs(csv_path), 0)
        csv_path.write_text("epoch,train_loss,val_loss\n1,0.5,0.4\n2,0.4,0.3\n3,0.3,0.2\n", encoding="utf-8")
        self.assertEqual(runner.count_csv_epochs(csv_path), 3)

    def test_parse_args(self) -> None:
        cmd = [
            "--dataset", str(self.dataset_dir),
            "--name", "exp_v4_test",
            "--epochs", "25",
            "--v8-weights", str(self.v8_weights),
            "--v11-weights", str(self.v11_weights),
            "--dry-run",
        ]
        args = runner.parse_args(cmd)
        self.assertEqual(args.name, "exp_v4_test")
        self.assertEqual(args.epochs, 25)
        self.assertEqual(args.device, "0")
        self.assertEqual(args.batch, 8)
        self.assertEqual(args.workers, 0)
        self.assertEqual(args.threads, 4)
        self.assertTrue(args.dry_run)

        with self.assertRaises(SystemExit):
            runner.parse_args(["--dataset", str(self.dataset_dir), "--name", "path/with/slash",
                              "--v8-weights", str(self.v8_weights), "--v11-weights", str(self.v11_weights)])


if __name__ == "__main__":
    unittest.main()
