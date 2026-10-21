"""Acceptance gates must preserve missing evidence and checkpoint identity."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.app import app
from backend.quality_metrics import assess_run, f1


class QualityMetricsTests(unittest.TestCase):
    def fixture(self):
        return {
            "id": "fixture-test", "model": "YOLO11", "split": "test",
            "checkpointSha256": "a" * 64, "pairedSha256": "a" * 64,
            "aggregate": {"precision": .96, "recall": .96, "map50": .97, "map5095": .7},
            "valAggregate": {"precision": .97, "recall": .97, "map50": .98, "map5095": .71},
            "perClass": {k: {"precision": .96, "recall": .96} for k in ("hat", "person")},
            "confusion": {"counts": [[96, 1, 2], [1, 96, 3], [3, 3, 0]], "labels": ["hat", "person", "background"], "axes": {"rows": "predicted", "columns": "true"}, "confidence": .35, "matchingIoU": .5},
            "speed": {"preprocess": 1., "inference": 20., "postprocess": 1.},
            "smallObjects": {"ap": .6, "support": 10, "method": "COCOeval bbox AP@[.50:.95]"},
            "cameraFps": 20.,
            "operatingPoint": {"confidence": .35, "source": "validation_calibrated", "targetsMet": True},
            "fixedMetrics": {"perClass": {k: {"precision": .96, "recall": .96} for k in ("hat", "person")}},
        }

    def rows(self, value):
        return {r["id"]: r for r in assess_run(value)["rows"]}

    def test_f1_missing_and_zero_are_different(self):
        self.assertIsNone(f1(None, .9))
        self.assertIsNone(f1(True, .9))
        self.assertIsNone(f1(float("nan"), .9))
        self.assertEqual(f1(0, 0), 0)
        self.assertAlmostEqual(f1(.932, .88), .9052538631346577)

    def test_accepted_requires_every_measured_gate(self):
        item = self.fixture()
        full = assess_run(item)
        self.assertTrue(full["summary"]["accepted"])
        self.assertEqual(full["summary"]["missing"], 0)
        for key in ("cameraFps", "smallObjects", "confusion", "speed"):
            row = copy.deepcopy(item)
            del row[key]
            result = assess_run(row)
            self.assertFalse(result["summary"]["accepted"], key)
            self.assertGreater(result["summary"]["missing"], 0, key)
        item["split"] = "val"
        self.assertFalse(assess_run(item)["summary"]["accepted"])

    def test_wrong_checkpoint_does_not_pass_generalization_gate(self):
        item = self.fixture()
        item["pairedSha256"] = "b" * 64
        self.assertGreater(assess_run(item)["summary"]["missing"], 0)
        self.assertFalse(assess_run(item)["summary"]["accepted"])

    def test_diagnostic_or_test_selected_confidence_cannot_be_accepted(self):
        for source, targets_met in (("validation_diagnostic", False), ("test_selected", True), ("validation_calibrated", False)):
            item = self.fixture()
            item["operatingPoint"].update(source=source, targetsMet=targets_met)
            self.assertFalse(assess_run(item)["summary"]["accepted"])

    def test_missing_speed_component_is_not_zero(self):
        item = self.fixture()
        del item["speed"]["postprocess"]
        result = assess_run(item)
        speed_rows = [r for r in result["rows"] if r["unit"] in ("ms", "fps") and "camera" not in r["id"].lower()]
        self.assertTrue(speed_rows)
        self.assertTrue(all(r["value"] is None for r in speed_rows))

    def test_invalid_small_object_method_is_missing(self):
        item = self.fixture()
        item["smallObjects"]["method"] = "filtered AP without area ignores"
        self.assertFalse(assess_run(item)["summary"]["accepted"])
        self.assertGreater(assess_run(item)["summary"]["missing"], 0)

    def test_confusion_axes_and_background_misses_matter(self):
        item = self.fixture()
        item["confusion"]["counts"] = [[10, 5, 100], [5, 10, 100], [85, 85, 0]]
        result = assess_run(item)
        values = [r["value"] for r in result["rows"] if "confusion" in r["id"].lower()]
        self.assertEqual(values, [.05])
        item["confusion"]["axes"] = {"rows": "true", "columns": "predicted"}
        self.assertGreater(assess_run(item)["summary"]["missing"], 0)


class QualityApiTests(unittest.TestCase):
    def test_empty_invalid_and_report_allowlist(self):
        client = TestClient(app)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with patch("backend.app.ROOT", root):
                self.assertEqual(client.get("/api/quality").json()["runs"], [])
                folder = root / "runs/quality"
                folder.mkdir(parents=True)
                (folder / "latest.json").write_text("broken")
                self.assertEqual(client.get("/api/quality").status_code, 503)
                payload = {"version": 1, "runs": []}
                (folder / "latest.json").write_text(json.dumps(payload))
                self.assertEqual(client.get("/api/quality").json(), payload)
                (folder / "assessment.md").write_text("measured report")
                self.assertEqual(client.get("/api/quality/reports/assessment.md").status_code, 200)
                self.assertEqual(client.get("/api/quality/reports/latest.json").status_code, 404)


if __name__ == "__main__":
    unittest.main()
