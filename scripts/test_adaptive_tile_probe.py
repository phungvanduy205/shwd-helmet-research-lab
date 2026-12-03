import unittest
from unittest.mock import patch

from PIL import Image

from scripts import serve_adaptive_tile_probe as probe


class AdaptiveTileProbeTests(unittest.TestCase):
    def test_small_frame_adds_tiles_without_dropping_original(self):
        original = {"merged_detections": [{"classId": 1, "confidence": .8, "box": [1, 1, 10, 10]}], "fullFrameOnly": True}
        added = {"classId": 0, "confidence": .7, "box": [30, 30, 40, 40]}
        hook = probe.make_tile_hook(lambda *args, **kwargs: original)
        with patch("scripts.serve_adaptive_tile_probe.predict_tiled", return_value={"proposals": [added], "passes": 4}):
            result = hook(object(), Image.new("RGB", (640, 480)), .05, "cpu")
        self.assertIn(original["merged_detections"][0], result["merged_detections"])
        self.assertIn(added, result["merged_detections"])
        self.assertFalse(result["fullFrameOnly"])
        self.assertTrue(result["adaptiveTileProbe"]["enabled"])

    def test_large_frame_does_not_run_tiles(self):
        original = {"merged_detections": [], "fullFrameOnly": True}
        hook = probe.make_tile_hook(lambda *args, **kwargs: original)
        with patch("scripts.serve_adaptive_tile_probe.predict_tiled") as tiled:
            result = hook(object(), Image.new("RGB", (1280, 720)), .05, "cpu")
        tiled.assert_not_called()
        self.assertTrue(result["fullFrameOnly"])
        self.assertFalse(result["adaptiveTileProbe"]["enabled"])


if __name__ == "__main__":
    unittest.main()
