"""Selection invariants; synthetic fixtures only, no ML dependencies."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.select_recall_checkpoint import build_report, rank_rows, write_report


def row(epoch, values=(.93, .91, .94, .92)):
    return {"epoch": epoch, "perClass": {
        "hat": dict(zip(("precision", "recall"), values[:2])),
        "person": dict(zip(("precision", "recall"), values[2:])),
    }}


class SelectionTests(unittest.TestCase):
    def test_weakest_metric_before_average_or_map(self):
        high_average = row(1, (.99, .90, .99, .99))
        high_average["map5095"] = .99
        ranked, rejected = rank_rows([high_average, row(2, (.92, .92, .92, .92))])
        self.assertEqual(ranked[0]["epoch"], 2)
        self.assertEqual(rejected, [])

    def test_tie_break_mean_then_earlier_epoch(self):
        ranked, _ = rank_rows([row(3), row(2), row(1, (.91, .91, .91, .91))])
        self.assertEqual([r["epoch"] for r in ranked], [2, 3, 1])

    def test_invalid_metrics_never_become_zero(self):
        for value in (None, True, float("nan"), float("inf"), -.01, 1.01, "0.9"):
            with self.subTest(value=value):
                ranked, rejected = rank_rows([row(1, (value, .9, .9, .9))])
                self.assertEqual(ranked, [])
                self.assertEqual(len(rejected), 1)
        self.assertEqual(len(rank_rows([{"epoch": 1}])[1]), 1)

    def test_duplicate_and_invalid_epochs_rejected(self):
        for rows in ([row(1), row(1)], [row(0)], [row(True)], [row(1.0)], [None], {}):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                rank_rows(rows)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = self.root / "run"
        (self.run / "weights").mkdir(parents=True)
        (self.run / "weights/epoch0.pt").write_bytes(b"epoch-zero")
        (self.run / "epoch-metrics.json").write_text(
            json.dumps({"version": 1, "rows": [row(1)]}), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_zero_based_mapping_and_hashes_no_source_writes(self):
        before = {p: p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        output = self.root / "selection.json"
        result = write_report(self.run, output)
        self.assertEqual(result["selected"]["checkpointFile"], "epoch0.pt")
        self.assertEqual(result["selected"]["checkpointSha256"],
                         hashlib.sha256(b"epoch-zero").hexdigest())
        self.assertEqual(result["status"], "NOT_ACCEPTED")
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), result)
        self.assertEqual(before, {p: p.read_bytes() for p in self.run.rglob("*") if p.is_file()})

    def test_missing_checkpoint_never_uses_best(self):
        (self.run / "weights/epoch0.pt").unlink()
        (self.run / "weights/best.pt").write_bytes(b"fallback forbidden")
        with self.assertRaises(FileNotFoundError):
            build_report(self.run)

    def test_refuse_existing_or_run_internal_output(self):
        output = self.root / "selection.json"
        output.write_text("preserve", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            write_report(self.run, output)
        self.assertEqual(output.read_text(), "preserve")
        with self.assertRaises(ValueError):
            write_report(self.run, self.run / "new.json")

    def test_source_changes_fail_closed(self):
        with patch("scripts.select_recall_checkpoint.sha256_file", side_effect=["a", "b"]):
            with self.assertRaises(RuntimeError):
                build_report(self.run)


if __name__ == "__main__":
    unittest.main()
