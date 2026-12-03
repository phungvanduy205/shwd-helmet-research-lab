"""Exercise crop-duplicate screening with synthetic images, no ML inference."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.audit_scene_pair_geometry import analyze_pair, run


def texture(seed):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 180, (640, 640), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (3, 3), .5)
    for _ in range(200):
        x, y = rng.integers(20, 620, 2)
        cv2.circle(image, (int(x), int(y)), int(rng.integers(4, 18)), int(rng.integers(30, 255)), 2)
    return image


class ScenePairTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.left = self.save('left.png', texture(42))
        self.right = self.save('crop.png', cv2.resize(texture(42)[55:590, 65:580], (640, 640)))

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, name, pixels):
        path = self.root / name
        ok, raw = cv2.imencode('.png', pixels)
        self.assertTrue(ok)
        path.write_bytes(raw.tobytes())
        return path

    def test_crop_resize_detected_without_accepting(self):
        before = [p.read_bytes() for p in (self.left, self.right)]
        result = analyze_pair(self.left, self.right)
        self.assertTrue(result['advisory_review_required'])
        self.assertGreaterEqual(result['inliers'], 12)
        self.assertFalse(result['accepted'])
        self.assertFalse(result['imported'])
        self.assertFalse(result['sceneIndependenceVerified'])
        self.assertEqual(before, [p.read_bytes() for p in (self.left, self.right)])

    def test_separately_seeded_texture_not_flagged_or_certified_distinct(self):
        other = self.save('other.png', texture(99))
        result = analyze_pair(self.left, other)
        self.assertFalse(result['advisory_review_required'])
        self.assertEqual(result['status'], 'INCONCLUSIVE')
        self.assertFalse(result['sceneIndependenceVerified'])

    def test_flat_image_inconclusive(self):
        flat = self.save('flat.png', np.zeros((640, 640), dtype=np.uint8))
        result = analyze_pair(flat, flat)
        self.assertEqual(result['status'], 'INCONCLUSIVE')
        self.assertIsNone(result['inlierFraction'])
        self.assertIsNone(result['homography'])

    def test_unicode_filename_and_unreadable_source(self):
        unicode_path = self.root / ('image_' + chr(0x1EA3) + '.png')
        unicode_path.write_bytes(self.left.read_bytes())
        self.assertTrue(analyze_pair(unicode_path, self.right)['advisory_review_required'])
        bad = self.root / 'bad.png'
        bad.write_bytes(b'not an image')
        with self.assertRaisesRegex(ValueError, 'Unreadable'):
            analyze_pair(bad, self.left)

    def test_cli_function_preserves_inputs_and_refuses_existing_output(self):
        pairs = self.root / 'pairs.json'
        pairs.write_text(json.dumps([{'id': 'pair-1', 'left': self.left.name, 'right': self.right.name}]))
        before = pairs.read_bytes()
        output = self.root / 'audit'
        result = run(pairs, output)
        self.assertEqual(result['status'], 'SCREEN_ONLY_NOT_ACCEPTED')
        self.assertEqual(pairs.read_bytes(), before)
        self.assertEqual(json.loads((output / 'report.json').read_text())['records'][0]['id'], 'pair-1')
        with self.assertRaises(FileExistsError):
            run(pairs, output)

    def test_duplicate_ids_and_unsafe_ids_rejected_before_output(self):
        pairs = self.root / 'pairs.json'
        row = {'id': 'same', 'left': self.left.name, 'right': self.right.name}
        for rows in ([row, row], [dict(row, id='../bad')], {'pairs': []}, [dict(row, left='missing.png')]):
            pairs.write_text(json.dumps(rows))
            with self.assertRaises((ValueError, FileNotFoundError)):
                run(pairs, self.root / 'output')
            self.assertFalse((self.root / 'output').exists())


if __name__ == '__main__':
    unittest.main()
