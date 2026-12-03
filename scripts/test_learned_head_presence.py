"""Candidate admission, confidence preservation, and background sampling regressions."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from backend.learned_head_presence import filter_learned_regions, load_profile
from scripts.train_head_presence_gate import intersects, sample_split


class LearnedPresenceTests(unittest.TestCase):
    def profile(self):
        return {"protocol": "head-presence-logistic-clip-v1", "encoderSha256": "a"*64,
                "coefficients": [1.0]+[0.0]*511, "bias": 0.0,
                "threshold": .5, "eligible": True, "sha256": "b"*64}

    def test_loader_rejects_wrong_encoder_nonfinite_or_failed_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"profile.json"
            cases = [{"eligible": False}, {"encoderSha256": "wrong"},
                     {"bias": float("nan")}, {"coefficients": [1.]}, {"threshold": True}]
            for patch in cases:
                path.write_text(json.dumps({**self.profile(), **patch}))
                with self.subTest(patch=patch), self.assertRaises(ValueError):
                    load_profile(path, "a"*64)
            path.write_text(json.dumps(self.profile()))
            self.assertEqual(load_profile(path, "a"*64)["threshold"], .5)

    def test_gate_discards_nonheads_without_changing_detector_class_or_score(self):
        class Encoder:
            def encode_image(self, tensors):
                features = torch.zeros((len(tensors), 512))
                features[:, 0] = torch.tensor([1., -1.])
                return features
        proposals = [{"box": [0, 0, 10, 10], "confidence": .37, "rawConfidence": .37, "classId": 0},
                     {"box": [10, 0, 20, 10], "confidence": .94, "rawConfidence": .94, "classId": 1}]
        original = copy.deepcopy(proposals)
        kept, dropped = filter_learned_regions(Image.new("RGB", (30, 30)), proposals, Encoder(),
                                               lambda crop: torch.zeros(3, 2, 2), self.profile())
        self.assertEqual(kept[0]["confidence"], .37)
        self.assertEqual(kept[0]["box"], original[0]["box"])
        self.assertEqual(kept[0]["classId"], 0)
        self.assertEqual(dropped[0]["confidence"], .94)
        self.assertEqual(proposals, original)

    def test_sampling_does_not_read_test_or_label_background_over_heads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"images/train").mkdir(parents=True)
            (root/"labels/train").mkdir(parents=True)
            Image.new("RGB", (100, 100)).save(root/"images/train/one.png")
            (root/"labels/train/one.txt").write_text("0 0.5 0.3 0.2 0.2\n")
            manifest = [{"id": "one", "split": "train", "output_image": "images/train/one.png", "output_label": "labels/train/one.txt"},
                        {"id": "test", "split": "test", "output_image": "missing-test.png", "output_label": "missing-test.txt"}]
            samples = sample_split(root, manifest, "train", 1, 812)
            self.assertEqual(len(samples), 2)
            head = next(row["box"] for row in samples if row["label"] == 0)
            negative = next(row["box"] for row in samples if row["label"] == 1)
            self.assertFalse(intersects(negative, head))
            self.assertTrue(all(row["split"] == "train" for row in samples))


if __name__ == "__main__":
    unittest.main()
