"""Unit tests for live occlusion training progress adapter and additive API field."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import ROOT, app
from backend.training_progress import (
    clean_error_message,
    normalize_model_id,
    parse_duration_seconds,
    parse_rate_seconds,
    parse_results_csv,
    read_log_tail,
    read_training_progress,
)


class TrainingProgressTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_normalize_model_id(self):
        self.assertEqual(normalize_model_id("yolov8"), "yolov8n")
        self.assertEqual(normalize_model_id("yolov8n"), "yolov8n")
        self.assertEqual(normalize_model_id("yolov8n_occlusion_20261021_cpu"), "yolov8n")
        self.assertEqual(normalize_model_id("yolo11"), "yolo11n")
        self.assertEqual(normalize_model_id("yolo11n"), "yolo11n")
        self.assertEqual(normalize_model_id("yolo11n_occlusion_20261021_cpu"), "yolo11n")
        self.assertIsNone(normalize_model_id(None))
        self.assertIsNone(normalize_model_id(""))

    def test_parse_duration_seconds(self):
        self.assertEqual(parse_duration_seconds("1.7s"), 1.7)
        self.assertEqual(parse_duration_seconds("30.9s"), 30.9)
        self.assertEqual(parse_duration_seconds("1:01"), 61.0)
        self.assertEqual(parse_duration_seconds("4:20"), 260.0)
        self.assertEqual(parse_duration_seconds("15:25"), 925.0)
        self.assertEqual(parse_duration_seconds("1:15:25"), 4525.0)
        self.assertIsNone(parse_duration_seconds(None))
        self.assertIsNone(parse_duration_seconds("invalid"))

    def test_parse_rate_seconds(self):
        self.assertEqual(parse_rate_seconds("1.6s/it"), 1.6)
        self.assertEqual(parse_rate_seconds("1.1it/s"), round(1.0 / 1.1, 3))
        self.assertEqual(parse_rate_seconds("3.0it/s"), round(1.0 / 3.0, 3))
        self.assertIsNone(parse_rate_seconds(None))
        self.assertIsNone(parse_rate_seconds("invalid"))

    def test_clean_error_message(self):
        raw = "RuntimeError: Source checkpoint mutated! D:\\CNTT\\Project\\runs\\best.pt was altered"
        cleaned = clean_error_message(raw)
        self.assertNotIn("D:\\CNTT", cleaned)
        self.assertIn("<path>", cleaned)

        unix_raw = "FileNotFoundError: /var/data/weights.pt missing"
        cleaned_unix = clean_error_message(unix_raw)
        self.assertNotIn("/var/data", cleaned_unix)
        self.assertIn("<path>", cleaned_unix)

    def test_ansi_crlf_and_partial_trailing_record(self):
        """Test ANSI escape sequences, CR/LF separation, and incomplete trailing record handling."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolov8n",
                "name": "yolov8n_occlusion_20261021_cpu",
                "epoch": 1,
                "total": 12,
                "phase": "training",
            }))

            log_dir = root / "docs" / "supplemental-data-research"
            log_dir.mkdir(parents=True)
            log_file = log_dir / "training-v3-cpu.log"

            # Log with ANSI ESC[K, CR/LF, valid record 77/641, followed by incomplete trailing fragment
            log_content = (
                b"\x1b[K       1/12         0G      1.459     0.6268     0.9127        119        640: 10% \xe2\x94\x81\xe2\x94\x81\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80 64/641 1.5s/it 1:30<14:20\r\n"
                b"\x1b[K       1/12         0G      1.450     0.6200     0.9100        125        640: 12% \xe2\x94\x81\xe2\x94\x81\xe2\x95\xb8\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80 77/641 1.4s/it 1:48<13:12\r"
                b"\x1b[K       1/12         0G      1.44"  # Incomplete trailing line
            )
            log_file.write_bytes(log_content)

            progress = read_training_progress(root)
            self.assertTrue(progress["available"])
            self.assertEqual(progress["phase"], "training")
            self.assertEqual(progress["epoch"], 1)
            self.assertEqual(progress["batchIndex"], 77)
            self.assertEqual(progress["batchTotal"], 641)
            self.assertEqual(progress["batchPercent"], round(100.0 * 77 / 641, 1))
            self.assertEqual(progress["elapsedSeconds"], 108.0)
            self.assertEqual(progress["etaSeconds"], 792.0)
            self.assertEqual(progress["losses"]["box"], 1.450)
            self.assertEqual(progress["losses"]["cls"], 0.6200)
            self.assertEqual(progress["losses"]["dfl"], 0.9100)

    def test_train_epoch_and_batch_with_csv(self):
        """Test active epoch 7 batch 560 observed from log while status has epoch 6 and CSV has 6 rows."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            # Status was set at epoch 6
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolov8n",
                "name": "yolov8n_occlusion_20261021_cpu",
                "epoch": 6,
                "total": 12,
                "phase": "training",
            }))

            # CSV has 6 completed epochs
            run_dir = root / "runs" / "yolov8n_occlusion_20261021_cpu"
            run_dir.mkdir(parents=True)
            csv_lines = [
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2\n"
            ]
            for ep in range(1, 7):
                csv_lines.append(f"{ep},{ep * 1000},1.4,0.6,0.9,0.92,0.88,0.93,0.60,1.4,0.57,0.98,0.0002,0.0002,0.0002\n")
            (run_dir / "results.csv").write_text("".join(csv_lines))

            # Log shows active training at epoch 7 batch 560/641
            log_dir = root / "docs" / "supplemental-data-research"
            log_dir.mkdir(parents=True)
            (log_dir / "training-v3-cpu.log").write_text(
                "       7/12         0G      1.399     0.5672     0.9551        160        640: 87% ━━━━━━━━━ 560/641 1.5s/it 15:25<2:02\n"
            )

            progress = read_training_progress(root)
            self.assertTrue(progress["available"])
            self.assertEqual(progress["epoch"], 7)  # Log epoch 7, NOT status epoch 6
            self.assertEqual(progress["completedEpochs"], 6)  # CSV rows count
            self.assertEqual(progress["batchIndex"], 560)
            self.assertEqual(progress["batchTotal"], 641)
            self.assertEqual(progress["batchPercent"], round(100.0 * 560 / 641, 1))
            self.assertEqual(progress["elapsedSeconds"], 925.0)
            self.assertEqual(progress["etaSeconds"], 122.0)
            self.assertEqual(progress["losses"]["box"], 1.399)
            self.assertEqual(progress["losses"]["cls"], 0.5672)
            self.assertEqual(progress["losses"]["dfl"], 0.9551)
            self.assertIsNotNone(progress["latestMetrics"])
            self.assertEqual(progress["latestMetrics"]["epoch"], 6)
            self.assertEqual(len(progress["history"]), 6)
            self.assertEqual(progress["models"][0]["id"], "yolov8n")
            self.assertEqual(progress["models"][0]["completedEpochs"], 6)
            self.assertEqual(progress["models"][0]["state"], "active")
            self.assertEqual(progress["models"][1]["id"], "yolo11n")
            self.assertEqual(progress["models"][1]["completedEpochs"], 0)
            self.assertEqual(progress["models"][1]["state"], "queued")

    def test_validation_phase_and_batch(self):
        """Test validation tqdm line newer than train line yields phase validation with val batch counts."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolov8n",
                "name": "yolov8n_occlusion_20261021_cpu",
                "epoch": 7,
                "total": 12,
                "phase": "training",
            }))

            run_dir = root / "runs" / "yolov8n_occlusion_20261021_cpu"
            run_dir.mkdir(parents=True)
            csv_lines = [
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2\n"
            ]
            for ep in range(1, 7):
                csv_lines.append(f"{ep},{ep * 1000},1.4,0.6,0.9,0.92,0.88,0.93,0.60,1.4,0.57,0.98,0.0002,0.0002,0.0002\n")
            (run_dir / "results.csv").write_text("".join(csv_lines))

            # Log has epoch 7 train line followed by validation tqdm line
            log_dir = root / "docs" / "supplemental-data-research"
            log_dir.mkdir(parents=True)
            log_text = (
                "       7/12         0G      1.399     0.5672     0.9551        160        640: 100% ━━━━━━━━━━━━ 641/641 1.5s/it 16:00\n"
                "Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 47% ━━━━━━━━━ 36/76 1.1it/s 30.9s<35.1s\n"
            )
            (log_dir / "training-v3-cpu.log").write_text(log_text)

            progress = read_training_progress(root)
            self.assertEqual(progress["phase"], "validation")
            self.assertEqual(progress["epoch"], 7)
            self.assertEqual(progress["batchIndex"], 36)
            self.assertEqual(progress["batchTotal"], 76)
            self.assertEqual(progress["batchPercent"], round(100.0 * 36 / 76, 1))
            self.assertEqual(progress["elapsedSeconds"], 30.9)
            self.assertEqual(progress["etaSeconds"], 35.1)
            self.assertEqual(progress["losses"]["box"], 1.399)  # Retained from epoch 7 train line

    def test_model_switch_cannot_reuse_v8_tail(self):
        """Test model switch to yolo11n in baseline_val ignores leftover yolov8n epoch 12 in log tail."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolo11n",
                "name": "yolo11n_occlusion_20261021_cpu",
                "epoch": 0,
                "total": 12,
                "phase": "baseline_val",
            }))
            # yolov8n completed and recorded in result.json
            (status_dir / "result.json").write_text(json.dumps({
                "models": {"yolov8n": {"provenance": {"completed_epochs": 12}}}
            }))

            # yolov8n has 12 CSV rows; yolo11n has no results.csv yet
            v8_dir = root / "runs" / "yolov8n_occlusion_20261021_cpu"
            v8_dir.mkdir(parents=True)
            csv_lines = [
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2\n"
            ]
            for ep in range(1, 13):
                csv_lines.append(f"{ep},{ep * 1000},1.3,0.5,0.9,0.93,0.88,0.93,0.60,1.4,0.57,0.98,0.0001,0.0001,0.0001\n")
            (v8_dir / "results.csv").write_text("".join(csv_lines))

            # Old log tail still has yolov8n's final epoch 12
            log_dir = root / "docs" / "supplemental-data-research"
            log_dir.mkdir(parents=True)
            (log_dir / "training-v3-cpu.log").write_text(
                "      12/12         0G      1.350     0.5400     0.9300        140        640: 100% ━━━━━━━━━━━━ 641/641 1.4s/it 14:30\n"
            )

            progress = read_training_progress(root)
            self.assertEqual(progress["model"], "yolo11n")
            self.assertEqual(progress["phase"], "baseline_val")
            self.assertEqual(progress["epoch"], 0)  # Must NOT be 12!
            self.assertEqual(progress["completedEpochs"], 0)
            self.assertIsNone(progress["batchIndex"])
            self.assertIsNone(progress["losses"]["box"])

            # Verify models array states
            models_dict = {m["id"]: m for m in progress["models"]}
            self.assertEqual(models_dict["yolov8n"]["state"], "completed")
            self.assertEqual(models_dict["yolov8n"]["completedEpochs"], 12)
            self.assertEqual(models_dict["yolo11n"]["state"], "active")
            self.assertEqual(models_dict["yolo11n"]["completedEpochs"], 0)

    def test_stale_vs_terminal(self):
        """Test ageSeconds > 120 marks state stale for nonterminal, but terminal states completed/failed override."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            status_file = status_dir / "status.json"
            status_file.write_text(json.dumps({
                "model": "yolov8n",
                "name": "yolov8n_occlusion_20261021_cpu",
                "epoch": 3,
                "total": 12,
                "phase": "training",
            }))

            run_dir = root / "runs" / "yolov8n_occlusion_20261021_cpu"
            run_dir.mkdir(parents=True)
            csv_lines = [
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2\n"
            ]
            for ep in range(1, 3):
                csv_lines.append(f"{ep},{ep * 1000},1.4,0.6,0.9,0.92,0.88,0.93,0.60,1.4,0.57,0.98,0.0002,0.0002,0.0002\n")
            csv_file = run_dir / "results.csv"
            csv_file.write_text("".join(csv_lines))

            log_dir = root / "docs" / "supplemental-data-research"
            log_dir.mkdir(parents=True)
            log_file = log_dir / "training-v3-cpu.log"
            log_file.write_text(
                "       3/12         0G      1.411     0.5799     0.9569        120        640: 50% ━━━━━━━━━ 320/641 1.5s/it 8:00<8:00\n"
            )

            t0 = 10000.0
            os.utime(status_file, (t0, t0))
            os.utime(log_file, (t0, t0))
            os.utime(csv_file, (t0, t0))

            # 1. Fresh (age 30s <= 120s) -> running
            prog_fresh = read_training_progress(root, now=t0 + 30.0)
            self.assertEqual(prog_fresh["state"], "running")
            self.assertFalse(prog_fresh["stale"])
            self.assertEqual(prog_fresh["ageSeconds"], 30.0)
            self.assertEqual(prog_fresh["etaSeconds"], 480.0)

            # 2. Stale (age 150s > 120s) -> stale, ETA omitted
            prog_stale = read_training_progress(root, now=t0 + 150.0)
            self.assertEqual(prog_stale["state"], "stale")
            self.assertTrue(prog_stale["stale"])
            self.assertEqual(prog_stale["ageSeconds"], 150.0)
            self.assertIsNone(prog_stale["etaSeconds"])

            # 3. Terminal completed (even if updated long ago, stale is False)
            status_file.write_text(json.dumps({
                "phase": "completed",
                "prefix": "occlusion_20261021_cpu",
                "result_file": "result.json",
            }))
            os.utime(status_file, (t0, t0))
            prog_completed = read_training_progress(root, now=t0 + 5000.0)
            self.assertEqual(prog_completed["state"], "completed")
            self.assertFalse(prog_completed["stale"])
            self.assertEqual(prog_completed["phase"], "completed")
            self.assertIsNone(prog_completed["etaSeconds"])

            # 4. Terminal failed
            status_file.write_text(json.dumps({
                "phase": "failed",
                "error": "RuntimeError: Source checkpoint mutated at D:\\CNTT\\best.pt",
            }))
            os.utime(status_file, (t0, t0))
            prog_failed = read_training_progress(root, now=t0 + 5000.0)
            self.assertEqual(prog_failed["state"], "failed")
            self.assertFalse(prog_failed["stale"])
            self.assertEqual(prog_failed["phase"], "failed")
            self.assertIsNone(prog_failed["etaSeconds"])
            self.assertIn("<path>", prog_failed["error"])
            self.assertNotIn("D:\\CNTT", prog_failed["error"])

    def test_unterminated_trailing_line_ignored_even_if_regex_matches(self):
        """Test trailing unterminated line is discarded even if regex-valid, reporting prior complete CR record."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolov8n",
                "name": "yolov8n_occlusion_20261021_cpu",
                "epoch": 1,
                "total": 12,
                "phase": "training",
            }))

            log_dir = root / "docs" / "supplemental-data-research"
            log_dir.mkdir(parents=True)
            log_file = log_dir / "training-v3-cpu.log"

            # Complete epoch 1 batch 10 ending with CR, followed by unterminated regex-valid batch 20
            raw_bytes = (
                b"       1/12         0G      1.459     0.6268     0.9127        119        640: 10% [bar] 10/641 1.5s/it 1:30<14:20\r"
                b"       1/12         0G      1.450     0.6200     0.9100        125        640: 12% [bar] 20/641"
            )
            log_file.write_bytes(raw_bytes)

            progress = read_training_progress(root)
            self.assertEqual(progress["epoch"], 1)
            self.assertEqual(progress["batchIndex"], 10)
            self.assertEqual(progress["losses"]["box"], 1.459)

    def test_model_switch_discards_old_val_and_train(self):
        """Test previous v8 train12 + val 76/76 followed by new model init without new val yields no old batch/epoch/loss."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolo11n",
                "name": "yolo11n_occlusion_20261021_cpu",
                "epoch": 0,
                "total": 12,
                "phase": "baseline_val",
            }))
            (status_dir / "result.json").write_text(json.dumps({
                "models": {"yolov8n": {"provenance": {"completed_epochs": 12}}}
            }))

            v8_dir = root / "runs" / "yolov8n_occlusion_20261021_cpu"
            v8_dir.mkdir(parents=True)
            v8_csv = ["epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2\n"]
            for ep in range(1, 13):
                v8_csv.append(f"{ep},{ep*1000},1.3,0.5,0.9,0.9,0.8,0.9,0.6,1.4,0.5,0.9,0.0001,0.0001,0.0001\n")
            (v8_dir / "results.csv").write_text("".join(v8_csv))

            # Old v8 train 12 + val 76/76, then new model init, but NO new validation lines yet
            log_dir = root / "docs" / "supplemental-data-research"
            log_dir.mkdir(parents=True)
            (log_dir / "training-v3-cpu.log").write_text(
                "      12/12         0G      1.350     0.5400     0.9300        140        640: 100% ━━━━━━━━━━━━ 641/641 1.4s/it 14:30\n"
                "Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━ 76/76 1.1it/s 1:12\n"
                "Model summary (fused): 73 layers, 3,132,950 parameters, 0 gradients, 8.6 GFLOPs (yolo11n)\n"
            )

            progress = read_training_progress(root)
            self.assertEqual(progress["model"], "yolo11n")
            self.assertEqual(progress["phase"], "baseline_val")
            self.assertEqual(progress["epoch"], 0)
            self.assertEqual(progress["completedEpochs"], 0)
            self.assertIsNone(progress["batchIndex"])
            self.assertIsNone(progress["batchTotal"])
            self.assertIsNone(progress["losses"]["box"])
            self.assertIsNone(progress["losses"]["cls"])
            self.assertIsNone(progress["losses"]["dfl"])

    def test_baseline_val_then_first_train_epoch(self):
        """Test matching new current-run baseline validation then first train epoch 1 (status still baseline_val) correctly parse."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolo11n",
                "name": "yolo11n_occlusion_20261021_cpu",
                "epoch": 0,
                "total": 12,
                "phase": "baseline_val",
            }))

            log_dir = root / "docs" / "supplemental-data-research"
            log_dir.mkdir(parents=True)
            log_file = log_dir / "training-v3-cpu.log"

            # Case A: Only baseline validation so far
            log_file.write_text(
                "Logging results to docs/model-quality/occlusion_20261021_cpu/eval_reports/baselineval-yolo11n\n"
                "Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 47% ━━━━━━━━━ 36/76 1.1it/s 30.9s<35.1s\n"
            )
            prog_val = read_training_progress(root)
            self.assertEqual(prog_val["model"], "yolo11n")
            self.assertEqual(prog_val["phase"], "baseline_val")
            self.assertEqual(prog_val["epoch"], 0)
            self.assertEqual(prog_val["batchIndex"], 36)
            self.assertEqual(prog_val["batchTotal"], 76)
            self.assertEqual(prog_val["elapsedSeconds"], 30.9)
            self.assertEqual(prog_val["etaSeconds"], 35.1)

            # Case B: Training epoch 1 starts while status is still baseline_val
            log_file.write_text(
                "Logging results to docs/model-quality/occlusion_20261021_cpu/eval_reports/baselineval-yolo11n\n"
                "Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━ 76/76 1.1it/s 1:12\n"
                "Logging results to runs/yolo11n_occlusion_20261021_cpu\n"
                "       1/12         0G      1.450     0.6200     0.9100        125        640: 12% ━━━━━━━━━ 77/641 1.4s/it 1:48<13:12\n"
            )
            prog_train = read_training_progress(root)
            self.assertEqual(prog_train["model"], "yolo11n")
            self.assertEqual(prog_train["phase"], "training")
            self.assertEqual(prog_train["epoch"], 1)
            self.assertEqual(prog_train["batchIndex"], 77)
            self.assertEqual(prog_train["batchTotal"], 641)
            self.assertEqual(prog_train["losses"]["box"], 1.450)
            self.assertEqual(prog_train["losses"]["cls"], 0.6200)
            self.assertEqual(prog_train["losses"]["dfl"], 0.9100)

    def test_malformed_status_overflow_and_safe_numeric(self):
        """Test status with overflow 1e309, negative numbers, and malformed fields gracefully defaults without 500."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            # 1e309 parses as float('inf') in standard json.loads
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolov8n",
                "total": 1e309,
                "epoch": 1e309,
                "phase": "training",
            }))

            progress = read_training_progress(root)
            self.assertTrue(progress["available"])
            self.assertEqual(progress["epochs"], 12)  # Safely fell back to default
            self.assertEqual(progress["epoch"], 0)

            # Negative numbers
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolov8n",
                "total": -10,
                "epoch": -5,
                "phase": "training",
            }))
            progress_neg = read_training_progress(root)
            self.assertEqual(progress_neg["epochs"], 12)
            self.assertEqual(progress_neg["epoch"], 0)

    def test_completed_runner_status_infers_last_model(self):
        """Test real completed runner status (only phase, prefix, result_file) infers last completed model from result.json."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            (status_dir / "status.json").write_text(json.dumps({
                "phase": "completed",
                "prefix": "occlusion_20261021_cpu",
                "result_file": str(status_dir / "result.json"),
            }))

            # result.json records both yolov8n and yolo11n completed
            (status_dir / "result.json").write_text(json.dumps({
                "models": {
                    "yolov8n": {"provenance": {"completed_epochs": 12}},
                    "yolo11n": {"provenance": {"completed_epochs": 12}},
                }
            }))

            # yolo11n has 12 CSV rows
            y11_dir = root / "runs" / "yolo11n_occlusion_20261021_cpu"
            y11_dir.mkdir(parents=True)
            csv_lines = ["epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2\n"]
            for ep in range(1, 13):
                csv_lines.append(f"{ep},{ep*1000},1.2,0.4,0.8,0.95,0.90,0.95,0.65,1.3,0.5,0.9,0.0001,0.0001,0.0001\n")
            (y11_dir / "results.csv").write_text("".join(csv_lines))

            progress = read_training_progress(root)
            self.assertEqual(progress["state"], "completed")
            self.assertEqual(progress["phase"], "completed")
            self.assertEqual(progress["model"], "yolo11n")  # Inferred last completed model, not yolov8n!
            self.assertEqual(progress["completedEpochs"], 12)
            self.assertEqual(progress["epoch"], 12)
            self.assertIsNone(progress["batchIndex"])
            self.assertIsNone(progress["etaSeconds"])
            self.assertEqual(progress["losses"], {"box": None, "cls": None, "dfl": None})

    def test_missing_and_corrupt_files(self):
        """Test graceful degradation when files are missing or corrupt."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            # 1. Non-existent experiment
            prog_missing = read_training_progress(root)
            self.assertFalse(prog_missing["available"])
            self.assertEqual(prog_missing["state"], "unavailable")
            self.assertIsNone(prog_missing["epoch"])
            self.assertEqual(prog_missing["history"], [])
            self.assertIsNone(prog_missing["latestMetrics"])

            # 2. Corrupted JSON status
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            (status_dir / "status.json").write_text("{broken json syntax: missing closing brace")

            prog_corrupt_json = read_training_progress(root)
            self.assertFalse(prog_corrupt_json["available"])
            self.assertEqual(prog_corrupt_json["state"], "unavailable")

            # 3. Corrupted log file bytes (invalid UTF-8 sequence)
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolov8n",
                "epoch": 1,
                "total": 12,
                "phase": "training",
            }))
            log_dir = root / "docs" / "supplemental-data-research"
            log_dir.mkdir(parents=True)
            (log_dir / "training-v3-cpu.log").write_bytes(b"\xff\xfe\x80\x81\x00\x00not a valid utf8")

            # Should not raise UnicodeDecodeError
            prog_corrupt_log = read_training_progress(root)
            self.assertTrue(prog_corrupt_log["available"])

    def test_csv_nulls_and_nonfinite(self):
        """Test strict validation of CSV rows: non-finite or out-of-range metrics parsed as null, not zero."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "results.csv"
            csv_content = (
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2\n"
                # Row 1: Valid
                "1,1286.25,1.44417,0.61565,0.97268,0.92679,0.87183,0.93329,0.59604,1.40171,0.57346,0.98366,0.00029,0.00029,0.00045\n"
                # Row 2: NaN and empty strings
                "2,2547.79,nan,,0.95777,null,0.88027,nan,0.59597,-1.40992,0.56812,0.98672,0.00027,0.00027,0.00027\n"
                # Row 3: Non-positive epoch (ignored)
                "0,3000.0,1.4,0.5,0.9,0.9,0.8,0.9,0.6,1.4,0.5,0.9,0.0002,0.0002,0.0002\n"
                # Row 4: Non-integer epoch (ignored)
                "3.5,3000.0,1.4,0.5,0.9,0.9,0.8,0.9,0.6,1.4,0.5,0.9,0.0002,0.0002,0.0002\n"
                # Row 5: Partial incomplete row (ignored)
                "5,4000.0,1.4\n"
                # Row 6: Out of range metric (> 1.0)
                "6,5000.0,1.4,0.5,0.9,1.5,0.8,0.9,0.6,1.4,0.5,0.9,0.0002,0.0002,0.0002\n"
            )
            csv_path.write_text(csv_content)

            history, mtime = parse_results_csv(csv_path)
            self.assertEqual(len(history), 3)  # Only rows 1, 2, and 6 valid

            # Row 1 checks
            self.assertEqual(history[0]["epoch"], 1)
            self.assertEqual(history[0]["precision"], 0.92679)
            self.assertEqual(history[0]["trainBoxLoss"], 1.44417)

            # Row 2 checks: nulls must be None, NOT 0.0! Negative loss must be None!
            self.assertEqual(history[1]["epoch"], 2)
            self.assertIsNone(history[1]["trainBoxLoss"])
            self.assertIsNone(history[1]["trainClsLoss"])
            self.assertIsNone(history[1]["precision"])
            self.assertIsNone(history[1]["map50"])
            self.assertIsNone(history[1]["valBoxLoss"])  # Negative loss rejected to None

            # Row 6 checks: precision 1.5 > 1.0 rejected to None
            self.assertEqual(history[2]["epoch"], 6)
            self.assertIsNone(history[2]["precision"])

    def test_no_old_workflow_authority(self):
        """Test old workflow.json from previous GPU job does not override current CPU occlusion experiment status."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runs = root / "runs"
            runs.mkdir(parents=True)
            # Old completed GPU workflow
            (runs / "workflow.json").write_text(json.dumps({
                "state": "completed",
                "runs": ["old_gpu_run"],
            }))
            (runs / "published").mkdir(parents=True)
            (runs / "published" / "results.json").write_text(json.dumps({
                "version": 1,
                "runs": [{"name": "old_gpu_run"}],
                "models": [{"id": "yolov8"}],
            }))

            # Current running CPU occlusion experiment
            status_dir = root / "docs" / "model-quality" / "occlusion_20261021_cpu"
            status_dir.mkdir(parents=True)
            (status_dir / "status.json").write_text(json.dumps({
                "model": "yolov8n",
                "name": "yolov8n_occlusion_20261021_cpu",
                "epoch": 7,
                "total": 12,
                "phase": "training",
            }))

            with patch("backend.app.ROOT", root):
                response = self.client.get("/api/experiments")
                self.assertEqual(response.status_code, 200)
                body = response.json()

                # Legacy workflow key is preserved
                self.assertEqual(body["workflow"]["state"], "completed")

                # But training key reflects the CPU occlusion experiment!
                self.assertTrue(body["training"]["available"])
                self.assertEqual(body["training"]["model"], "yolov8n")
                self.assertIn(body["training"]["phase"], ("training", "validation"))
                self.assertNotEqual(body["training"]["state"], "completed")

    def test_additive_api_field_preserves_legacy_api(self):
        """Test GET /api/experiments retains published, workflow, and progress contracts while adding training."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runs = root / "runs"
            (runs / "example").mkdir(parents=True)
            (runs / "workflow.json").write_text(json.dumps({"state": "running", "runs": ["example"]}))
            (runs / "example" / "status.json").write_text(json.dumps({"epoch": 4, "epochs": 100}))

            with patch("backend.app.ROOT", root):
                response = self.client.get("/api/experiments")
                self.assertEqual(response.status_code, 200)
                body = response.json()

                # Existing legacy keys preserved intact
                self.assertIn("workflow", body)
                self.assertEqual(body["workflow"]["state"], "running")
                self.assertIn("progress", body)
                self.assertEqual(body["progress"][0]["epoch"], 4)
                self.assertIn("runs", body)
                self.assertIn("models", body)

                # Additive training field present
                self.assertIn("training", body)
                self.assertFalse(body["training"]["available"])
                self.assertEqual(body["training"]["state"], "unavailable")

    def test_live_system_adapter_smoke(self):
        """Smoke test reading live occlusion experiment artifacts without mutating anything."""
        progress = read_training_progress(ROOT)
        if not progress.get("available"):
            self.skipTest("Live occlusion experiment artifacts not present")

        self.assertRegex(progress["experiment"], r"^[A-Za-z0-9_-]+$")
        self.assertIsInstance(progress["device"], str)
        self.assertIsInstance(progress["epochs"], int)
        self.assertGreaterEqual(progress["epochs"], 1)

        # Dynamic invariant model matching active/current status in models IDs
        model_ids = [m["id"] for m in progress["models"]]
        self.assertIn(progress["model"], model_ids)
        self.assertIn(progress["model"], ("yolov8n", "yolo11n"))
        self.assertEqual(model_ids, ["yolov8n", "yolo11n"])

        # Epochs and progress within legal bounds
        self.assertIsInstance(progress["epoch"], int)
        self.assertGreaterEqual(progress["epoch"], 0)
        self.assertLessEqual(progress["epoch"], progress["epochs"])
        self.assertIsInstance(progress["completedEpochs"], int)
        self.assertGreaterEqual(progress["completedEpochs"], 0)
        self.assertLessEqual(progress["completedEpochs"], progress["epochs"])

        self.assertIsInstance(progress["history"], list)
        self.assertLessEqual(len(progress["history"]), progress["epochs"])

        self.assertIn(progress["state"], ("running", "stale", "completed", "failed"))
        if progress["latestMetrics"] is not None:
            self.assertIsInstance(progress["latestMetrics"], dict)
            self.assertIn("epoch", progress["latestMetrics"])


class SelectedTrainingSourceTests(unittest.TestCase):
    def test_selected_run_and_log_do_not_reuse_old_experiment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "backend").mkdir()
            names = {"yolov8n": "hard_new_v8", "yolo11n": "hard_new_11"}
            (root / "backend/training-progress-source.json").write_text(json.dumps({
                "experiment": "hard_new", "runs": names,
            }))
            status_dir = root / "docs/model-quality/hard_new"
            status_dir.mkdir(parents=True)
            (status_dir / "status.json").write_text(json.dumps({
                "phase": "training", "model": "yolov8", "epoch": 1, "total": 20,
            }))
            run = root / "runs/hard_new_v8"
            run.mkdir(parents=True)
            (run / "results.csv").write_text("epoch,time\n1,100\n")
            (status_dir / "training.log").write_text(
                "Starting training hard_new_v8\n"
                "       2/20 0G 1.4 0.6 0.9 125 640: 50% bar 5/10 1.0s/it 5s<5s\n"
            )
            old = root / "docs/supplemental-data-research"
            old.mkdir(parents=True)
            (old / "training-v3-cpu.log").write_text(
                "       12/12 0G 1.4 0.6 0.9 125 640: 100% bar 641/641 1.0s/it 5s\n"
            )
            result = read_training_progress(root)
            self.assertEqual(result["experiment"], "hard_new")
            self.assertEqual(result["epochs"], 20)
            self.assertEqual(result["completedEpochs"], 1)
            self.assertEqual(result["epoch"], 2)
            self.assertEqual(result["batchIndex"], 5)
            self.assertEqual(result["models"][1]["completedEpochs"], 0)

    def test_invalid_selector_does_not_escape_project(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "backend").mkdir()
            (root / "backend/training-progress-source.json").write_text(json.dumps({
                "experiment": "../../other", "runs": {"yolov8n": "x", "yolo11n": "y"},
            }))
            result = read_training_progress(root)
            self.assertEqual(result["experiment"], "occlusion_20261021_cpu")
            self.assertFalse(result["available"])


class EpochTelemetryAdditiveParsingTests(unittest.TestCase):
    def test_f1_calculation_zero_and_missing(self):
        """Test F1 is harmonic mean of P and R, 0.0 when zero, and None when either is missing."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "results.csv"
            csv_path.write_text(
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0\n"
                # Row 1: Valid P and R -> F1 = 2 * 0.92 * 0.88 / (0.92 + 0.88) = 0.89956
                "1,100.0,1.0,0.5,0.8,0.92,0.88,0.95,0.60,1.1,0.5,0.9,0.001\n"
                # Row 2: P=0, R=0 -> F1 = 0.0
                "2,200.0,1.0,0.5,0.8,0.0,0.0,0.0,0.0,1.1,0.5,0.9,0.001\n"
                # Row 3: P=0.5, R=0.0 -> F1 = 0.0
                "3,300.0,1.0,0.5,0.8,0.5,0.0,0.0,0.0,1.1,0.5,0.9,0.001\n"
                # Row 4: P is missing (null/nan) -> F1 is None
                "4,400.0,1.0,0.5,0.8,nan,0.88,0.95,0.60,1.1,0.5,0.9,0.001\n"
                # Row 5: R is missing -> F1 is None
                "5,500.0,1.0,0.5,0.8,0.92,,0.95,0.60,1.1,0.5,0.9,0.001\n"
            )
            history, _ = parse_results_csv(csv_path)
            self.assertEqual(len(history), 5)
            self.assertEqual(history[0]["f1"], 0.89956)
            self.assertEqual(history[1]["f1"], 0.0)
            self.assertEqual(history[2]["f1"], 0.0)
            self.assertIsNone(history[3]["f1"])
            self.assertIsNone(history[4]["f1"])

    def test_total_loss_train_and_val_and_gap(self):
        """Test trainLoss and valLoss sum all 3 only when all are known, and gap is val-train."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "results.csv"
            csv_path.write_text(
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0\n"
                # Row 1: All 3 known for train and val
                "1,100.0,1.2,0.4,0.6,0.9,0.9,0.9,0.6,1.5,0.5,0.7,0.001\n"
                # Row 2: train/cls_loss missing -> trainLoss is None, gap is None
                "2,200.0,1.2,nan,0.6,0.9,0.9,0.9,0.6,1.5,0.5,0.7,0.001\n"
                # Row 3: val/dfl_loss missing -> valLoss is None, gap is None
                "3,300.0,1.2,0.4,0.6,0.9,0.9,0.9,0.6,1.5,0.5,,0.001\n"
            )
            history, _ = parse_results_csv(csv_path)
            self.assertEqual(len(history), 3)

            # Row 1: trainLoss = 1.2 + 0.4 + 0.6 = 2.2, valLoss = 1.5 + 0.5 + 0.7 = 2.7, gap = 0.5
            self.assertEqual(history[0]["trainLoss"], 2.2)
            self.assertEqual(history[0]["valLoss"], 2.7)
            self.assertEqual(history[0]["valTrainLossGap"], 0.5)

            # Row 2: trainLoss is None -> valTrainLossGap is None even though valLoss is 2.7
            self.assertIsNone(history[1]["trainLoss"])
            self.assertEqual(history[1]["valLoss"], 2.7)
            self.assertIsNone(history[1]["valTrainLossGap"])

            # Row 3: valLoss is None -> valTrainLossGap is None even though trainLoss is 2.2
            self.assertEqual(history[2]["trainLoss"], 2.2)
            self.assertIsNone(history[2]["valLoss"])
            self.assertIsNone(history[2]["valTrainLossGap"])

    def test_epoch_seconds_consecutive_and_timer_reset(self):
        """Test epochSeconds difference of cumulative seconds for consecutive epochs, null on reset/discontinuity."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "results.csv"
            csv_path.write_text(
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0\n"
                # Row 1: First row -> epochSeconds is None
                "1,1000.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,0.001\n"
                # Row 2: Consecutive (2 == 1+1), diff = 1500 - 1000 = 500.0
                "2,1500.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,0.001\n"
                # Row 3: Consecutive (3 == 2+1), but diff is negative (timer reset to 1200) -> epochSeconds is None
                "3,1200.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,0.001\n"
                # Row 4: Consecutive (4 == 3+1), diff = 1800 - 1200 = 600.0
                "4,1800.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,0.001\n"
                # Row 5: Non-consecutive (6 != 4+1) -> epochSeconds is None
                "6,3000.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,0.001\n"
            )
            history, _ = parse_results_csv(csv_path)
            self.assertEqual(len(history), 5)
            self.assertIsNone(history[0]["epochSeconds"])
            self.assertEqual(history[1]["epochSeconds"], 500.0)
            self.assertIsNone(history[2]["epochSeconds"])
            self.assertEqual(history[3]["epochSeconds"], 600.0)
            self.assertIsNone(history[4]["epochSeconds"])

    def test_learning_rate_parsing(self):
        """Test learningRate extracted from lr/pg0."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "results.csv"
            csv_path.write_text(
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0\n"
                "1,100.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,0.00045\n"
                "2,200.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,nan\n"
            )
            history, _ = parse_results_csv(csv_path)
            self.assertEqual(history[0]["learningRate"], 0.00045)
            self.assertIsNone(history[1]["learningRate"])

    def test_sidecar_epoch_alignment_and_absence(self):
        """Test perClass joined from epoch-metrics.json by exact epoch, null when absent."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "results.csv"
            csv_path.write_text(
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0\n"
                "1,100.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,0.001\n"
                "2,200.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,0.001\n"
                "3,300.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,0.001\n"
            )

            # Case A: No sidecar present -> perClass is None for all
            history_no_sidecar, _ = parse_results_csv(csv_path)
            for row in history_no_sidecar:
                self.assertIsNone(row["perClass"])

            # Case B: Sidecar with epoch 1 and 2
            sidecar_path = root / "epoch-metrics.json"
            sidecar_data = {
                "version": 1,
                "rows": [
                    {
                        "epoch": 1,
                        "perClass": {
                            "hat": {
                                "precision": 0.92,
                                "recall": 0.88,
                                "f1": 0.89956,
                                "map50": 0.94,
                                "map5095": 0.62,
                                "support": 1500,
                            },
                            "person": {
                                "precision": 0.85,
                                "recall": 0.80,
                                "f1": 0.82424,
                                "map50": 0.89,
                                "map5095": 0.55,
                                "support": 2000,
                            },
                        },
                    },
                    {
                        "epoch": 2,
                        "perClass": {
                            "hat": {
                                "precision": 0.93,
                                "recall": 0.89,
                                "f1": 0.90956,
                                "map50": 0.95,
                                "map5095": 0.63,
                                "support": 1500,
                            },
                            "person": None,  # Missing in validation
                        },
                    },
                ],
            }
            sidecar_path.write_text(json.dumps(sidecar_data))

            history_with_sidecar, _ = parse_results_csv(csv_path)
            self.assertEqual(len(history_with_sidecar), 3)

            # Epoch 1: both classes present
            pc1 = history_with_sidecar[0]["perClass"]
            self.assertIsNotNone(pc1)
            self.assertEqual(pc1["hat"]["precision"], 0.92)
            self.assertEqual(pc1["hat"]["support"], 1500)
            self.assertEqual(pc1["person"]["precision"], 0.85)

            # Epoch 2: hat present, person is None
            pc2 = history_with_sidecar[1]["perClass"]
            self.assertIsNotNone(pc2)
            self.assertEqual(pc2["hat"]["precision"], 0.93)
            self.assertIsNone(pc2["person"])

            # Epoch 3: not in sidecar -> None
            self.assertIsNone(history_with_sidecar[2]["perClass"])

    def test_sidecar_malformed_and_ontology_rejection(self):
        """Test malformed JSON, version mismatch, oversized files, and unexpected classes are safely rejected."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "results.csv"
            csv_path.write_text(
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0\n"
                "1,100.0,1.0,0.5,0.8,0.9,0.8,0.9,0.6,1.0,0.5,0.8,0.001\n"
            )
            sidecar_path = root / "epoch-metrics.json"

            # 1. Version != 1 rejected
            sidecar_path.write_text(json.dumps({"version": 2, "rows": [{"epoch": 1, "perClass": {"hat": {"precision": 0.9}}}]}))
            h, _ = parse_results_csv(csv_path)
            self.assertIsNone(h[0]["perClass"])

            # 2. Corrupted JSON rejected
            sidecar_path.write_text("{corrupt json syntax")
            h, _ = parse_results_csv(csv_path)
            self.assertIsNone(h[0]["perClass"])

            # 3. Mismatched ontology (class 'car' or 'dog') rejected
            sidecar_path.write_text(json.dumps({
                "version": 1,
                "rows": [{"epoch": 1, "perClass": {"dog": {"precision": 0.9}}}]
            }))
            h, _ = parse_results_csv(csv_path)
            self.assertIsNone(h[0]["perClass"])

    def test_deduplicate_epochs_safely(self):
        """Test resume duplicate epoch rows in results.csv are safely deduped to the latest occurrence."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "results.csv"
            csv_path.write_text(
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0\n"
                "1,100.0,1.4,0.6,0.9,0.90,0.85,0.90,0.55,1.4,0.6,0.9,0.001\n"
                # Old crashed attempt at epoch 2
                "2,200.0,1.3,0.5,0.8,0.91,0.86,0.91,0.56,1.3,0.5,0.8,0.001\n"
                # Resumed run repeats epoch 2 with better loss and updated time
                "2,210.0,1.1,0.4,0.7,0.93,0.88,0.93,0.58,1.2,0.4,0.7,0.001\n"
                "3,320.0,1.0,0.3,0.6,0.94,0.89,0.94,0.60,1.1,0.3,0.6,0.001\n"
            )
            history, _ = parse_results_csv(csv_path)
            self.assertEqual(len(history), 3)
            self.assertEqual(history[0]["epoch"], 1)
            self.assertEqual(history[1]["epoch"], 2)
            self.assertEqual(history[1]["seconds"], 210.0)  # Latest row for epoch 2
            self.assertEqual(history[1]["trainBoxLoss"], 1.1)
            self.assertEqual(history[1]["epochSeconds"], 110.0)  # 210.0 - 100.0
            self.assertEqual(history[2]["epoch"], 3)
            self.assertEqual(history[2]["epochSeconds"], 110.0)  # 320.0 - 210.0


if __name__ == "__main__":
    unittest.main()
