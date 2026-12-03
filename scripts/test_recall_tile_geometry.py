import unittest

from scripts.recall_tile_geometry import tile_windows, transform_labels


class TileGeometryTests(unittest.TestCase):
    def test_coverage_and_overlap(self):
        windows = tile_windows(1920, 1080)
        self.assertIn((512, 0, 1152, 640), windows)
        self.assertIn((1280, 440, 1920, 1080), windows)
        self.assertEqual(len(windows), len(set(windows)))
        self.assertTrue(all(r-l == 640 and b-t == 640 for l, t, r, b in windows))

    def test_small_image_not_upscaled(self):
        self.assertEqual(tile_windows(320, 240), [(0, 0, 320, 240)])

    def test_exact_pixel_transform(self):
        rows = transform_labels([(0, .5, .5, .1, .2)], 1000, 500, (320, 0, 960, 500))
        self.assertAlmostEqual(rows[0][1], 180 / 640)
        self.assertAlmostEqual(rows[0][3], 100 / 640)
        self.assertAlmostEqual(rows[0][4], .2)

    def test_boundary_fragment_rejects_whole_tile(self):
        self.assertIsNone(transform_labels([(1, .64, .5, .1, .1)], 1000, 500, (0, 0, 640, 500)))

    def test_context_loss_rejects(self):
        self.assertIsNone(transform_labels([(1, .625, .5, .024, .1)], 1000, 500, (0, 0, 640, 500)))

    def test_parent_boundary_allowed(self):
        self.assertEqual(len(transform_labels([(1, .05, .5, .1, .1)], 1000, 500, (0, 0, 640, 500))), 1)

    def test_outside_box_not_retained(self):
        self.assertEqual(transform_labels([(1, .9, .5, .1, .1)], 1000, 500, (0, 0, 640, 500)), [])

    def test_invalid_labels_fail_closed(self):
        for row in [(2, .5, .5, .1, .1), (0, float('nan'), .5, .1, .1), (0, .1, .1, .5, .5)]:
            with self.assertRaises(ValueError):
                transform_labels([row], 1000, 500, (0, 0, 640, 500))


if __name__ == '__main__':
    unittest.main()
