import json
import importlib.util
import unittest
from pathlib import Path


class RecallV14BuilderTests(unittest.TestCase):
    def test_scripts_are_importable(self):
        scripts = Path(__file__).resolve().parent
        for name in ("build_recall_v14", "build_recall_v14_crops"):
            spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            assert spec and spec.loader
            spec.loader.exec_module(module)

    def test_frozen_counts_are_documented(self):
        root = Path(__file__).resolve().parents[1]
        summary = json.loads((root / "datasets" / "shwd_reviewed_v13_corrected_candidate" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["counts"], {"train": 7000, "val": 1500, "test": 1500})


if __name__ == "__main__":
    unittest.main()
