import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from scripts.audit_recall_tile_yield import audit


class AuditTests(unittest.TestCase):
    def fixture(self, root, split='train'):
        image = root / 'sample.png'
        label = root / 'sample.txt'
        Image.new('RGB', (1000, 500)).save(image)
        label.write_text('0 0.5 0.5 0.02 0.04\n', encoding='utf-8')
        row = {'id': 'sample', 'split': split, 'image': image.name, 'label': label.name,
               'sha256': hashlib.sha256(image.read_bytes()).hexdigest(),
               'label_sha256': hashlib.sha256(label.read_bytes()).hexdigest(),
               'source_group': 'scene-1', 'provenance': {'source': 'synthetic-test'}}
        (root / 'manifest.json').write_text(json.dumps([row]), encoding='utf-8')
        return row

    def test_yield_does_not_write_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            self.fixture(root)
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            report = audit(root)
            self.assertEqual(report['issues'], [])
            self.assertEqual(report['counts']['usable_positive_tiles'], 2)
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

    def test_val_hash_checked_but_never_tiled(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            self.fixture(root, 'val')
            report = audit(root)
            self.assertEqual(report['counts']['hash_verified_val'], 1)
            self.assertNotIn('candidate_tiles', report['counts'])

    def test_changed_label_is_issue_not_usable_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            self.fixture(root)
            (root / 'sample.txt').write_text('', encoding='utf-8')
            report = audit(root)
            self.assertEqual(len(report['issues']), 1)
            self.assertNotIn('candidate_tiles', report['counts'])

    def test_split_leakage_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            row = self.fixture(root)
            (root / 'manifest.json').write_text(json.dumps([row, dict(row, split='test')]), encoding='utf-8')
            report = audit(root)
            self.assertEqual(report['cross_split_source_groups']['scene-1'], ['test', 'train'])
            self.assertEqual(len(report['cross_split_image_hashes']), 1)


if __name__ == '__main__':
    unittest.main()
