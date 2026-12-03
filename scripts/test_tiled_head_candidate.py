"""Protect tile geometry, confidence and duplicate handling in the isolated probe."""
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts import tiled_head_candidate as candidate


class FakeBoxes:
    def __init__(self, rows):
        self.xyxy = np.array([r[0] for r in rows], dtype=float).reshape(-1, 4)
        self.cls = np.array([r[1] for r in rows], dtype=float)
        self.conf = np.array([r[2] for r in rows], dtype=float)

    def cpu(self):
        return self


class PixelDetector:
    """An image marker exposes incorrect crop offsets without a neural network."""
    def predict(self, image, **kwargs):
        pixels = np.asarray(image)
        yy, xx = np.where(pixels[:, :, 0] > 0)
        rows = [] if not len(xx) else [([xx.min(), yy.min(), xx.max()+1, yy.max()+1], 0, .8)]
        return [SimpleNamespace(boxes=FakeBoxes(rows))]


class TiledHeadCandidateTests(unittest.TestCase):
    def test_maps_crop_coordinates_and_merges_full_frame_duplicate(self):
        image = np.zeros((400, 600, 3), dtype=np.uint8)
        image[300:310, 500:510, 0] = 255
        result = candidate.predict_tiled(PixelDetector(), Image.fromarray(image), tile_size=256)
        self.assertEqual(len(result["detections"]), 1)
        self.assertEqual(result["detections"][0]["box"], [500., 300., 510., 310.])
        self.assertGreater(result["passes"], 1)

    def test_internal_threshold_never_promotes_weak_confidence(self):
        rows = [{"classId": 0, "box": [1, 1, 11, 11], "confidence": .20},
                {"classId": 1, "box": [20, 1, 30, 11], "confidence": .35}]
        self.assertEqual(candidate.merge_candidates(rows, confidence=.35), [rows[1]])

    def test_conflicting_classes_do_not_emit_two_heads(self):
        rows = [{"classId": 0, "box": [10, 10, 20, 20], "confidence": .8},
                {"classId": 1, "box": [10, 10, 20, 20], "confidence": .7}]
        self.assertEqual(candidate.merge_candidates(rows), [rows[0]])

    def test_adjacent_heads_survive_nms(self):
        rows = [{"classId": 0, "box": [10, 10, 20, 20], "confidence": .8},
                {"classId": 0, "box": [18, 10, 28, 20], "confidence": .7}]
        self.assertEqual(candidate.merge_candidates(rows), rows)

    def test_rejects_internal_seam_but_keeps_original_image_edge(self):
        seam = candidate.map_candidate([0, 10, 10, 20], 0, .8, (100, 0, 356, 256), (600, 400))
        edge = candidate.map_candidate([0, 10, 10, 20], 0, .8, (0, 0, 256, 256), (600, 400))
        self.assertIsNone(seam)
        self.assertEqual(edge["box"], [0., 10., 10., 20.])

    def test_no_extra_tile_pass_when_image_already_fits(self):
        result = candidate.predict_tiled(PixelDetector(), Image.new("RGB", (320, 240)), tile_size=640)
        self.assertEqual(result["passes"], 1)
        self.assertEqual(result["detections"], [])

    def test_invalid_settings_fail_before_inference(self):
        for settings in ({"confidence": float("nan")}, {"discovery_confidence": 1.1},
                         {"tile_size": 0}, {"overlap": 1}, {"tile_imgsz": 641}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                candidate.predict_tiled(PixelDetector(), Image.new("RGB", (320, 240)), **settings)

    def test_invalid_detector_class_or_geometry_fails(self):
        for box, cls, score in [([1, 2, 3, 4], 2, .8), ([1, 2, 1, 4], 0, .8),
                                ([1, 2, 3, 4], 1.5, .8), ([1, 2, 3, 4], True, .8),
                                ([1, 2, 3, 4], 0, 1.1), ([1, 2, 3, 4], 0, float("nan"))]:
            with self.subTest(box=box, cls=cls, score=score), self.assertRaises(ValueError):
                candidate.map_candidate(box, cls, score, (0, 0, 100, 100), (100, 100))

    def test_merge_rejects_invalid_capacity_instead_of_keeping_one(self):
        for capacity in (0, -1, True, 1.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                candidate.merge_candidates([], max_det=capacity)


if __name__ == "__main__":
    unittest.main()
