"""Unit tests for head research progress API without model/dataset loading."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from fastapi import HTTPException

from backend.head_research import build_head_research, get_head_report, DATASET_CONTRACT, EXPERIMENT, REPORT_STEM


class TestHeadResearch(unittest.TestCase):
    def test_report_link_only_exists_after_document_created(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(build_head_research(root)['reports'], [])
            target = root / 'docs/reports' / f'{REPORT_STEM}.docx'
            target.parent.mkdir(parents=True)
            target.write_bytes(b'test document route fixture')
            self.assertEqual(len(build_head_research(root)['reports']), 1)
            with patch('backend.head_research.ROOT', root):
                response = get_head_report('docx')
                self.assertEqual(response.filename, target.name)

    def test_report_route_rejects_arbitrary_files(self):
        for extension in ('../active.json', 'py', 'zip'):
            with self.subTest(extension=extension), self.assertRaises(HTTPException):
                get_head_report(extension)

    def test_invalid_counters_and_json_types_stay_unknown(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root / 'runs' / EXPERIMENT
            folder.mkdir(parents=True)
            progress = folder / 'progress.json'
            progress.write_text('[]', encoding='utf-8')
            self.assertEqual(build_head_research(root)['state'], 'unknown')
            progress.write_text(json.dumps({'state':'training', 'model':'yolov8',
                'epoch':'7', 'total':12, 'batchIndex':1000, 'batchTotal':788}), encoding='utf-8')
            model = build_head_research(root)['models'][0]
            self.assertIsNone(model['currentEpoch'])
            self.assertIsNone(model['batchIndex'])
            self.assertIsNone(model['completedEpochs'])

    def test_missing_progress(self):
        with tempfile.TemporaryDirectory() as td:
            res = build_head_research(root=Path(td))
            self.assertEqual(res["protocol"], "head-localization-nc1-v6")
            self.assertFalse(res["servingActivated"])
            self.assertEqual(res["state"], "unknown")
            self.assertIsNone(res["activeModel"])
            self.assertEqual(len(res["models"]), 2)
            self.assertEqual(res["models"][0]["state"], "unknown")
            self.assertEqual(res["models"][1]["state"], "unknown")
            self.assertTrue(len(res["warnings"]) > 0)

    def test_training_v8_active_v11_queued(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exp_dir = root / "runs" / EXPERIMENT
            exp_dir.mkdir(parents=True)
            prog = {
                "state": "training",
                "model": "yolov8",
                "epoch": 5,
                "total": 12,
                "batchIndex": 117,
                "batchTotal": 788,
                "updatedAt": "2026-10-22T10:00:00Z",
            }
            (exp_dir / "progress.json").write_text(json.dumps(prog), encoding="utf-8")

            # YOLOv8 directory and CSV with 4 rows
            v8_dir = exp_dir / "yolov8"
            v8_dir.mkdir()
            rows = [
                {"epoch": "1", "metrics/precision(B)": "0.75", "metrics/recall(B)": "0.70", "metrics/mAP50(B)": "0.72", "metrics/mAP50-95(B)": "0.45"},
                {"epoch": "2", "metrics/precision(B)": "0.80", "metrics/recall(B)": "0.74", "metrics/mAP50(B)": "0.78", "metrics/mAP50-95(B)": "0.50"},
                {"epoch": "3", "metrics/precision(B)": "0.83", "metrics/recall(B)": "0.78", "metrics/mAP50(B)": "0.81", "metrics/mAP50-95(B)": "0.55"},
                {"epoch": "4", "metrics/precision(B)": "0.86", "metrics/recall(B)": "0.81", "metrics/mAP50(B)": "0.85", "metrics/mAP50-95(B)": "0.60"},
            ]
            with (v8_dir / "results.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["epoch", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"])
                writer.writeheader()
                writer.writerows(rows)

            now = datetime(2026, 10, 22, 10, 0, 30, tzinfo=timezone.utc)
            res = build_head_research(root=root, now=now)

            self.assertEqual(res["state"], "training")
            self.assertEqual(res["activeModel"], "yolov8")
            self.assertFalse(res["stale"])
            self.assertEqual(res["dataset"], DATASET_CONTRACT)

            v8 = next(m for m in res["models"] if m["id"] == "yolov8")
            self.assertEqual(v8["state"], "training")
            self.assertEqual(v8["completedEpochs"], 4)
            self.assertEqual(v8["currentEpoch"], 5)
            self.assertEqual(v8["batchIndex"], 117)
            self.assertEqual(v8["batchTotal"], 788)
            self.assertAlmostEqual(v8["metrics"]["precision"], 0.86)
            self.assertAlmostEqual(v8["delta"]["precision"], 0.03)

            v11 = next(m for m in res["models"] if m["id"] == "yolo11")
            self.assertEqual(v11["state"], "queued")
            self.assertEqual(v11["completedEpochs"], 0)
            self.assertIsNone(v11["currentEpoch"])
            self.assertIsNone(v11["batchIndex"])

    def test_stale_detection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exp_dir = root / "runs" / EXPERIMENT
            exp_dir.mkdir(parents=True)
            prog = {
                "state": "training",
                "model": "yolov8",
                "epoch": 2,
                "total": 12,
                "batchIndex": 10,
                "batchTotal": 788,
                "updatedAt": "2026-10-22T08:00:00Z",
            }
            (exp_dir / "progress.json").write_text(json.dumps(prog), encoding="utf-8")
            now = datetime(2026, 10, 22, 8, 3, 0, tzinfo=timezone.utc)  # 180s > 120s
            res = build_head_research(root=root, now=now)
            self.assertTrue(res["stale"])

    def test_bad_json_and_nan_csv(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exp_dir = root / "runs" / EXPERIMENT
            v8_dir = exp_dir / "yolov8"
            v8_dir.mkdir(parents=True)

            # Corrupt progress.json
            (exp_dir / "progress.json").write_text("{corrupt json content...", encoding="utf-8")

            # CSV with NaN and 0.0
            with (v8_dir / "results.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"])
                writer.writerow(["1", "NaN", "0.0", "0.5", "nan"])
                writer.writerow(["not_an_epoch", "0.1", "0.2", "0.3", "0.4"])  # malformed row

            res = build_head_research(root=root)
            self.assertEqual(res["state"], "unknown")
            v8 = next(m for m in res["models"] if m["id"] == "yolov8")
            self.assertEqual(v8["completedEpochs"], 1)  # only 1 valid row
            self.assertIsNone(v8["metrics"]["precision"])  # NaN preserved as None
            self.assertEqual(v8["metrics"]["recall"], 0.0)  # 0.0 preserved as 0.0, not None
            self.assertIsNone(v8["metrics"]["map50_95"])  # nan preserved as None

    def test_both_completed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exp_dir = root / "runs" / EXPERIMENT
            exp_dir.mkdir(parents=True)
            (exp_dir / "progress.json").write_text(json.dumps({"state": "completed", "total": 12}), encoding="utf-8")

            for mid in ("yolov8", "yolo11"):
                m_dir = exp_dir / mid
                m_dir.mkdir()
                (m_dir / "status.json").write_text(json.dumps({"state": "completed", "epoch": 12, "total": 12}), encoding="utf-8")
                with (m_dir / "results.csv").open("w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["epoch", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"])
                    for i in range(1, 13):
                        writer.writerow([str(i), "0.90", "0.88", "0.91", "0.65"])

            res = build_head_research(root=root)
            self.assertEqual(res["state"], "completed")
            for m in res["models"]:
                self.assertEqual(m["state"], "completed")
                self.assertEqual(m["completedEpochs"], 12)
                self.assertIsNotNone(m["metrics"])


if __name__ == "__main__":
    unittest.main()
