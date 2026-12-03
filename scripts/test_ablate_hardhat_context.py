"""Corrupted caches and reordered source selections must fail before fitting."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.ablate_hardhat_context import load_stratified_cache


class CacheIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.crops = {s: [{'crop_id': f'{s}-{n}', 'class_id': n, 'split': s} for n in (0, 1)]
                      for s in ('train', 'val')}
        meta = {'experiment': 'stratified_head_training', 'seed': 42,
            'controls': {'train_per_class': 1, 'val_per_class': 1, 'crop_expansion': .12},
            'digests': {'source_manifest_sha256': 'a' * 64, 'expected_manifest_sha256': 'a' * 64}}
        (self.path / 'experiment.json').write_text(json.dumps(meta))
        (self.path / 'head.json').write_text('{}')
        self.write_selection(self.crops['train'] + self.crops['val'])
        for split in ('train', 'val'):
            torch.save({'features': torch.nn.functional.normalize(torch.ones(2, 512), dim=1),
                        'labels': torch.tensor([0, 1])}, self.path / f'{split}-features.pt')
        self.pin = self.path / 'pin.json'
        self.repin()

    def write_selection(self, records):
        (self.path / 'selected-crops.jsonl').write_text('\n'.join(json.dumps(r) for r in records))

    def repin(self):
        names = ('selected-crops.jsonl', 'train-features.pt', 'val-features.pt', 'head.json', 'experiment.json')
        self.pin.write_text(json.dumps({'hashes': {n: hashlib.sha256((self.path / n).read_bytes()).hexdigest()
                                                   for n in names}}))

    def load(self):
        with patch('scripts.ablate_hardhat_context.validate_manifest', return_value=[]), \
                patch('scripts.ablate_hardhat_context.select_crops', return_value=self.crops):
            return load_stratified_cache(self.path, self.path, 'a' * 64, self.pin)

    def test_exact_cache_preserves_labels(self):
        _, crops, caches, _ = self.load()
        self.assertEqual(crops, self.crops)
        self.assertEqual(caches['train'][1].tolist(), [0, 1])

    def test_cache_bytes_modified_after_pin_rejected(self):
        with (self.path / 'train-features.pt').open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            self.load()

    def test_labels_reordered_even_with_current_sha_rejected(self):
        path = self.path / 'val-features.pt'
        cache = torch.load(path, weights_only=True)
        cache['labels'] = torch.tensor([1, 0])
        torch.save(cache, path)
        self.repin()
        with self.assertRaisesRegex(ValueError, 'Invalid feature or label'):
            self.load()

    def test_reordered_or_test_selection_rejected(self):
        for records in (self.crops['val'] + self.crops['train'],
                        self.crops['train'] + [{'split': 'test', 'class_id': 0}]):
            self.write_selection(records)
            self.repin()
            with self.assertRaisesRegex(ValueError, 'deterministic source labels/order'):
                self.load()

    def test_nonfinite_feature_rejected(self):
        path = self.path / 'train-features.pt'
        cache = torch.load(path, weights_only=True)
        cache['features'][0, 0] = float('nan')
        torch.save(cache, path)
        self.repin()
        with self.assertRaisesRegex(ValueError, 'Invalid feature or label'):
            self.load()


if __name__ == '__main__':
    unittest.main()
