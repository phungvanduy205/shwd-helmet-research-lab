import unittest

from scripts.prepare_p2_scene_check import blocked


class SceneOverlapTests(unittest.TestCase):
    def setUp(self):
        self.row = {"id": "new", "source_filename": "source.rf.123.jpg",
                    "file_sha256": "a" * 64, "phash": "0x0", "phash_mirror": "0x0"}

    def test_exact_and_source_variant_overlap_are_blocked(self):
        for reference in ({"id": "new"}, {"sha256": "a" * 64},
                          {"source_filename": "source.rf.other.jpg"}):
            with self.subTest(reference=reference):
                self.assertTrue(blocked(self.row, [reference]))

    def test_near_perceptual_neighbor_is_held(self):
        self.assertTrue(blocked(self.row, [{"phash": "0x3f"}]))

    def test_distinct_scene_can_proceed(self):
        self.assertFalse(blocked(self.row, [{"id": "old", "phash": "0xffff"}]))


if __name__ == "__main__":
    unittest.main()
