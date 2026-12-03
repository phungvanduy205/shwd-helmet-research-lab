"""Synthetic counts and input-identity checks; no weights or inference."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.score_frozen_predictions import score_cache
from scripts.summarize_v11_cached_predictions import compute_sha256
from scripts.test_summarize_v11_cached_predictions import create_synthetic_fixture


class FrozenScoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def fixture(self, predictions, images=None):
        if images is None:
            images = [{"file_name": "a.jpg", "labels": [(0, .5, .5, .2, .2)]}]
        files = create_synthetic_fixture(self.root, images, predictions)
        self.manifest = Path(files["dataset"])
        self.manifest.rename(self.manifest.with_name("manifest.json"))
        self.manifest = self.manifest.with_name("manifest.json")
        self.dataset = self.manifest.parent
        self.predictions = Path(files["predictions"])
        self.sha = compute_sha256(self.manifest)

    def score(self, split="val", confidence=.35):
        return score_cache(self.dataset, split, self.predictions, confidence, self.sha)

    @staticmethod
    def pred(cat=1, score=.35, box=None, name="a.jpg"):
        return {"file_name": name, "category_id": cat, "score": score,
                "bbox": box or [40, 40, 20, 20]}

    def test_exact_confidence_duplicate_and_background_partition(self):
        self.fixture([self.pred(score=.8), self.pred(), self.pred(box=[1, 1, 5, 5]),
                      self.pred(score=.349)])
        report = self.score()
        self.assertEqual(report["metrics"]["per_class"]["hat"]["tp"], 1)
        self.assertEqual(report["metrics"]["per_class"]["hat"]["fp"], 2)
        self.assertEqual(report["falsePositivePartition"]["hat"],
                         {"background": 1, "classConfusion": 0, "duplicateOrCompeting": 1})

    def test_wrong_class_has_localization_without_joint_recall(self):
        self.fixture([self.pred(cat=2)])
        r = self.score()
        self.assertEqual(r["metrics"]["localization"]["recall"], 1)
        self.assertEqual(r["jointRecall"], 0)
        self.assertEqual(r["metrics"]["per_class"]["hat"]["fn"], 1)
        self.assertEqual(r["falsePositivePartition"]["person"]["classConfusion"], 1)

    def test_empty_predictions_are_false_negatives_not_missing_images(self):
        self.fixture([])
        r = self.score()
        self.assertEqual(r["imageCount"], 1)
        self.assertEqual(r["metrics"]["per_class"]["hat"]["fn"], 1)
        self.assertEqual(r["metrics"]["per_class"]["hat"]["recall"], 0)

    def test_test_split_and_manifest_are_preserved(self):
        self.fixture([self.pred(name="test.jpg")], [
            {"file_name": "val.jpg", "split": "val", "labels": [(1, .5, .5, .1, .1)]},
            {"file_name": "test.jpg", "split": "test", "labels": [(0, .5, .5, .2, .2)]},
        ])
        before = self.manifest.read_bytes()
        r = self.score("test")
        self.assertEqual(r["split"], "test")
        self.assertEqual(r["imageCount"], 1)
        self.assertEqual(r["metrics"]["per_class"]["hat"]["tp"], 1)
        self.assertEqual(r["metrics"]["per_class"]["person"]["gt"], 0)
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_unknown_filename_and_missing_split_fail(self):
        self.fixture([self.pred(name="unknown.jpg")])
        with self.assertRaises(ValueError):
            self.score()
        with self.assertRaises(ValueError):
            self.score("test")

    def test_manifest_image_and_label_hashes_fail(self):
        self.fixture([])
        self.sha = "0" * 64
        with self.assertRaises(ValueError):
            self.score()
        self.sha = compute_sha256(self.manifest)
        rows = json.loads(self.manifest.read_text(encoding="utf-8"))
        for key in ("image", "label"):
            path = Path(rows[0][key])
            original = path.read_bytes()
            path.write_bytes(original + b"changed")
            with self.assertRaises(ValueError):
                self.score()
            path.write_bytes(original)

    def test_invalid_confidence(self):
        self.fixture([])
        for value in (True, float("nan"), 0, 1.1, "0.35"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.score(confidence=value)

    def test_size_bin_boundaries_in_original_pixels(self):
        self.fixture([], [{"file_name": "a.jpg", "labels": [
            (0, .2, .2, .15, .15), (0, .5, .5, .16, .16), (1, .7, .7, .32, .32),
        ]}])
        bins = self.score()["metrics"]["size_bins"]
        for name in ("tiny", "small", "larger"):
            self.assertEqual(bins[name]["localization"]["gt_count"], 1)


if __name__ == "__main__":
    unittest.main()
