import unittest
from unittest.mock import patch

from PIL import Image

from scripts import serve_fixed_tile_probe as probe


class FixedTileServingTests(unittest.TestCase):
    def test_hook_keeps_original_proposals_and_records_experiment(self):
        existing = {"classId": 1, "confidence": .6, "box": [1, 1, 11, 11]}
        added = {"classId": 0, "confidence": .7, "box": [40, 40, 50, 50]}
        original = lambda *a, **k: {"merged_detections": [existing], "fullFrameOnly": True}
        hook = probe.make_tile_hook(original)
        with patch("scripts.serve_fixed_tile_probe.predict_tiled", return_value={"proposals": [added], "passes": 5}):
            result = hook(object(), Image.new("RGB", (640, 480)), .05, "cpu")
        self.assertEqual(len(result["merged_detections"]), 2)
        self.assertIn(existing, result["merged_detections"])
        self.assertIn(added, result["merged_detections"])
        self.assertFalse(result["fullFrameOnly"])
        self.assertEqual(result["fixedTileProbe"]["tileSize"], 320)

    def test_small_image_without_additional_tiles_keeps_original(self):
        original = {"merged_detections": [], "fullFrameOnly": True}
        hook = probe.make_tile_hook(lambda *a, **k: original)
        with patch("scripts.serve_fixed_tile_probe.predict_tiled", return_value={"proposals": [], "passes": 1}):
            result = hook(object(), Image.new("RGB", (100, 100)), .05, "cpu")
        self.assertTrue(result["fullFrameOnly"])
        self.assertEqual(original, {"merged_detections": [], "fullFrameOnly": True})


if __name__ == "__main__":
    unittest.main()
