"""Unit tests for epoch telemetry callback and per-class extraction."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from scripts.epoch_telemetry import (
    _clean_metric_val,
    _clean_support_val,
    _extract_per_class_metrics,
    _is_final_eval_call,
    _upsert_epoch_metrics,
    attach_epoch_telemetry,
    record_epoch,
)


class MockMetricBox:
    def __init__(self, ap_class_index, class_results, f1_vals=None):
        self.ap_class_index = ap_class_index
        self._class_results = class_results
        self.f1 = f1_vals or []

    def class_result(self, i: int):
        return self._class_results[i]


class MockDetMetrics:
    def __init__(self, ap_class_index, class_results, nt_per_class=None):
        self.box = MockMetricBox(ap_class_index, class_results)
        self.ap_class_index = ap_class_index
        self.nt_per_class = nt_per_class

    def class_result(self, i: int):
        return self.box.class_result(i)


def create_mock_trainer(
    save_dir: Path,
    epoch: int = 0,
    epochs: int = 10,
    val_arg: bool = True,
    names: dict | None = None,
    ap_class_index: list | None = None,
    class_results: list | None = None,
    nt_per_class: list | None = None,
):
    """Build a lightweight mock Ultralytics trainer for telemetry testing."""
    if names is None:
        names = {0: "hat", 1: "person"}
    if ap_class_index is None:
        ap_class_index = [0, 1]
    if class_results is None:
        class_results = [
            (0.92, 0.88, 0.94, 0.62),  # hat
            (0.85, 0.80, 0.89, 0.55),  # person
        ]
    if nt_per_class is None:
        nt_per_class = [1500, 2000]

    val_metrics = MockDetMetrics(ap_class_index, class_results, nt_per_class)
    validator = SimpleNamespace(metrics=val_metrics, names=names)

    trainer = SimpleNamespace(
        save_dir=str(save_dir),
        epoch=epoch,
        epochs=epochs,
        args=SimpleNamespace(val=val_arg),
        stopper=SimpleNamespace(possible_stop=False),
        stop=False,
        data={"names": names},
        validator=validator,
    )
    return trainer


class EpochTelemetryTests(unittest.TestCase):
    def test_fractional_support_and_boolean_metrics_are_invalid(self):
        self.assertIsNone(_clean_support_val(1.5))
        self.assertIsNone(_clean_support_val(True))
        self.assertIsNone(_clean_metric_val(True))

    def test_actual_class_index_mapping_including_missing_class(self):
        """Test extraction correctly maps class IDs, preserving metrics for present class and null for missing."""
        with tempfile.TemporaryDirectory() as folder:
            save_dir = Path(folder)
            # Only class 0 ('hat') present in ap_class_index; class 1 ('person') is missing from validation
            trainer = create_mock_trainer(
                save_dir,
                epoch=0,
                epochs=10,
                ap_class_index=[0],
                class_results=[(0.91, 0.85, 0.93, 0.61)],
                nt_per_class=[1450, 0],
            )
            record_epoch(trainer)

            sidecar = save_dir / "epoch-metrics.json"
            self.assertTrue(sidecar.is_file())
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], 1)
            self.assertEqual(len(data["rows"]), 1)

            row = data["rows"][0]
            self.assertEqual(row["epoch"], 1)  # 1-based matching results.csv
            pc = row["perClass"]
            self.assertIsNotNone(pc)

            # Class 0 ('hat') has full metrics and computed harmonic F1
            hat = pc["hat"]
            self.assertEqual(hat["precision"], 0.91)
            self.assertEqual(hat["recall"], 0.85)
            self.assertEqual(hat["f1"], round(2 * 0.91 * 0.85 / (0.91 + 0.85), 5))
            self.assertEqual(hat["map50"], 0.93)
            self.assertEqual(hat["map5095"], 0.61)
            self.assertEqual(hat["support"], 1450)

            # Class 1 ('person') was missing from validation -> must remain null/None
            self.assertIsNone(pc["person"])

    def test_both_classes_extracted_correctly(self):
        """Test extraction when both SHWD classes are present in validation."""
        with tempfile.TemporaryDirectory() as folder:
            save_dir = Path(folder)
            trainer = create_mock_trainer(save_dir, epoch=1, epochs=10)
            record_epoch(trainer)

            sidecar = save_dir / "epoch-metrics.json"
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            row = data["rows"][0]
            self.assertEqual(row["epoch"], 2)
            pc = row["perClass"]
            self.assertIsNotNone(pc["hat"])
            self.assertIsNotNone(pc["person"])
            self.assertEqual(pc["hat"]["precision"], 0.92)
            self.assertEqual(pc["person"]["precision"], 0.85)
            self.assertEqual(pc["person"]["support"], 2000)

    def test_mismatched_ontology_rejected(self):
        """Test rejection when trainer names do not match SHWD classes."""
        with tempfile.TemporaryDirectory() as folder:
            save_dir = Path(folder)

            # Case 1: COCO classes {0: 'person', 1: 'bicycle'}
            coco_trainer = create_mock_trainer(
                save_dir,
                names={0: "person", 1: "bicycle"},
            )
            record_epoch(coco_trainer)

            sidecar = save_dir / "epoch-metrics.json"
            # Row recorded with perClass = None due to ontology rejection
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertIsNone(data["rows"][0]["perClass"])

            # Case 2: Extra 3rd class {0: 'hat', 1: 'person', 2: 'vest'}
            extra_trainer = create_mock_trainer(
                save_dir,
                epoch=1,
                names={0: "hat", 1: "person", 2: "vest"},
            )
            record_epoch(extra_trainer)
            data2 = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertIsNone(data2["rows"][1]["perClass"])

    def test_atomic_upsert_dedupes_and_leaves_no_tmp_files(self):
        """Test atomic upsert preserves existing rows, updates duplicates, and cleans temp files."""
        with tempfile.TemporaryDirectory() as folder:
            save_dir = Path(folder)

            # 1. Record epoch 1
            t1 = create_mock_trainer(save_dir, epoch=0, epochs=5)
            record_epoch(t1)

            # 2. Record epoch 2
            t2 = create_mock_trainer(save_dir, epoch=1, epochs=5)
            record_epoch(t2)

            sidecar = save_dir / "epoch-metrics.json"
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(len(data["rows"]), 2)
            self.assertEqual(data["rows"][0]["epoch"], 1)
            self.assertEqual(data["rows"][1]["epoch"], 2)

            # 3. Re-record epoch 2 (simulate resume or retry of epoch 2 with different values)
            t2_retry = create_mock_trainer(
                save_dir,
                epoch=1,
                epochs=5,
                class_results=[(0.99, 0.99, 0.99, 0.99), (0.95, 0.95, 0.95, 0.95)],
            )
            record_epoch(t2_retry)

            data_updated = json.loads(sidecar.read_text(encoding="utf-8"))
            # Still 2 rows, epoch 2 updated, no duplicates!
            self.assertEqual(len(data_updated["rows"]), 2)
            self.assertEqual(data_updated["rows"][1]["epoch"], 2)
            self.assertEqual(data_updated["rows"][1]["perClass"]["hat"]["precision"], 0.99)

            # Verify no temporary files remain
            tmp_files = list(save_dir.glob("*.tmp*"))
            self.assertEqual(len(tmp_files), 0)

    def test_skipped_validation_epoch_does_not_record_stale_metrics(self):
        """Test non-validation epoch (val=False and not final) skips recording."""
        with tempfile.TemporaryDirectory() as folder:
            save_dir = Path(folder)
            # args.val = False, epoch 0 of 10 (not final, not stopping)
            trainer = create_mock_trainer(save_dir, epoch=0, epochs=10, val_arg=False)
            record_epoch(trainer)

            sidecar = save_dir / "epoch-metrics.json"
            self.assertFalse(sidecar.exists())

    def test_duplicate_final_eval_callback_skipped(self):
        """Test final_eval callback is intercepted and does not overwrite last epoch with best.pt."""
        with tempfile.TemporaryDirectory() as folder:
            save_dir = Path(folder)
            trainer = create_mock_trainer(save_dir, epoch=9, epochs=10)

            # Normal last epoch (epoch 10) records
            record_epoch(trainer)
            sidecar = save_dir / "epoch-metrics.json"
            self.assertTrue(sidecar.is_file())
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(len(data["rows"]), 1)
            self.assertEqual(data["rows"][0]["epoch"], 10)

            # When Ultralytics runs final_eval(), it executes inside a final_eval frame:
            def final_eval():
                record_epoch(trainer)

            final_eval()

            # Sidecar must not have recorded an extra or altered entry
            data_after = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(len(data_after["rows"]), 1)

            # Also test when epoch >= epochs
            trainer_beyond = create_mock_trainer(save_dir, epoch=10, epochs=10)
            record_epoch(trainer_beyond)
            data_beyond = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(len(data_beyond["rows"]), 1)

    def test_attach_epoch_telemetry(self):
        """Test attach_epoch_telemetry registers callback on model."""
        mock_model = MagicMock()
        attach_epoch_telemetry(mock_model)
        mock_model.add_callback.assert_called_once_with("on_fit_epoch_end", record_epoch)

    def test_logging_failure_warns_and_does_not_abort(self):
        """Test that filesystem or formatting errors issue warnings rather than crashing training."""
        trainer = create_mock_trainer(Path("/invalid/nonexistent/directory/that/cannot/exist"), epoch=0, epochs=5)
        # Should not raise exception
        with self.assertWarns(UserWarning):
            record_epoch(trainer)


if __name__ == "__main__":
    unittest.main()
