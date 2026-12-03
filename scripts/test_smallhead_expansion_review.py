import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_smallhead_expansion_review import boxes, render, sha
from stage_smallhead_expansion import identity_fields, rgb_identity, stage


class ReviewTests(unittest.TestCase):
    def test_invalid_label_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/"label.txt"
            for line in ("2 .5 .5 .1 .1", "0 nan .5 .1 .1", "0 .5 .5 0 .1", "0 .5 .5 .1"):
                path.write_text(line, encoding="utf-8")
                with self.assertRaises(ValueError):
                    boxes(path, 640, 640)

    def test_small_is_measured_at_native_resolution(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/"label.txt"
            path.write_text("0 .5 .5 .03 .1\n1 .7 .7 .1 .1\n", encoding="utf-8")
            self.assertEqual([b["small"] for b in boxes(path, 640, 640)], [True, False])
            self.assertEqual([b["small"] for b in boxes(path, 1280, 1280)], [False, False])

    def test_render_preserves_source_and_keeps_pending(self):
        with tempfile.TemporaryDirectory() as name:
            image, label = Path(name)/"image.jpg", Path(name)/"label.txt"
            Image.new("RGB", (640, 640), "white").save(image)
            label.write_text("0 .5 .5 .03 .1\n1 .7 .7 .1 .1\n", encoding="utf-8")
            before = (sha(image), sha(label))
            record = {"id": "fixture", "image": str(image), "label": str(label),
                      "file_sha256": before[0], "actual_label_sha256": before[1], "source_split": "train"}
            _, evidence = render(record, 1)
            self.assertEqual(before, (sha(image), sha(label)))
            self.assertFalse(evidence["accepted"])
            self.assertEqual(evidence["class_boxes_all"], {"0": 1, "1": 1})
            self.assertEqual(evidence["class_boxes_small_le24"], {"0": 1})
            record["source_split"] = "test"
            with self.assertRaises(AssertionError):
                render(record, 1)

    def test_mismatched_source_hash_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            image, label = Path(name)/"image.jpg", Path(name)/"label.txt"
            Image.new("RGB", (100, 100)).save(image)
            label.write_text("0 .5 .5 .1 .1", encoding="utf-8")
            record = {"id": "fixture", "image": str(image), "label": str(label),
                      "file_sha256": "0"*64, "actual_label_sha256": sha(label), "source_split": "train"}
            with self.assertRaises(AssertionError):
                render(record, 1)

    def test_rgb_dimensions_and_both_conventions(self):
        image = Image.new("RGB", (100, 100))
        identities = rgb_identity(image)
        self.assertEqual(len(identities), 2)
        self.assertFalse(identities & rgb_identity(Image.new("RGB", (50, 200))))
        self.assertEqual(identity_fields({"rgb_hashes": list(identities)})[1], identities)

    def test_prior_exclusion_identity_conventions(self):
        self.assertEqual(identity_fields({"image_sha256": "a"*64, "rgb_sha256": "b"*64})[:2],
                         ({"a"*64}, {"b"*64}))

    def test_mixed_review_decisions_cover_every_rendered_image(self):
        for name in ("small-nohelmet-mixed-review-20261109", "small-barehead-prefiltered-review-20261109",
                     "small-barehead-prefiltered-round2-20261109", "small-barehead-prefiltered-round4-20261109"):
            with self.subTest(packet=name):
                packet = Path(__file__).resolve().parents[1]/"docs/model-quality"/name
                evidence = json.loads((packet/"expansion-object-review-v3/manifest.json").read_text())
                decision = json.loads((packet/"expansion-object-decisions-v3.json").read_text())
                approved, held = set(decision["approved_source_indices"]), set(map(int, decision["held_reasons"]))
                self.assertFalse(approved & held)
                self.assertEqual(approved | held, {r["source_index"] for r in evidence["records"]})
                self.assertTrue(all(decision["held_reasons"].values()))
                self.assertFalse(decision["human_reviewed"])
                self.assertTrue(all(e["class_boxes_small_le24"].get("1", 0) > 0
                                    for e in evidence["records"] if e["source_index"] in approved))

    def test_review_decisions_exhaustive_and_disjoint(self):
        packet = Path(__file__).resolve().parents[1]/"docs/model-quality/large-construction1000-review-20261109"
        selection = json.loads((packet/"expansion-screening-v3.json").read_text())["source_indices"]
        decision = json.loads((packet/"expansion-object-decisions-v3.json").read_text())
        approved = set(decision["approved_source_indices"])
        held = set(map(int, decision["held_reasons"]))
        self.assertFalse(approved & held)
        self.assertEqual(approved | held, set(selection))
        self.assertFalse(decision["human_reviewed"])

    def test_outside_project_refused_before_writes(self):
        with tempfile.TemporaryDirectory() as name:
            base = Path(name)
            with self.assertRaises(ValueError):
                stage(base, base/"output", base/"pilot")
            self.assertFalse((base/"output").exists())

    def test_corrected_round3_is_exhaustive_and_withdraws_bad_admission(self):
        root = Path(__file__).resolve().parents[1]
        packet = root/"docs/model-quality/small-barehead-prefiltered-round3-20261109"
        decision = json.loads((packet/"expansion-object-decisions-v3-corrected.json").read_text())
        approved, held = set(decision["approved_source_indices"]), set(map(int, decision["held_reasons"]))
        self.assertFalse(approved & held)
        self.assertEqual(approved | held, set(range(1, 65)))
        self.assertFalse({15, 20, 37, 48, 54, 55, 60} & approved)
        withdrawal = json.loads((packet/"withdrawal-first-decisions.json").read_text())
        base = root/withdrawal["withdrawn_pilot"]
        self.assertEqual(json.loads((base/"summary.json").read_text())["status"], "WITHDRAWN_DO_NOT_TRAIN")
        with self.assertRaisesRegex(ValueError, "withdrawn"):
            stage(base, root/"tmp/withdrawal-test-output", root/"tmp/withdrawal-test-pilot")


if __name__ == "__main__":
    unittest.main()
