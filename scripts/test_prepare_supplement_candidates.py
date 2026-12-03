"""Exercise intake against actual images, labels and isolated filesystem fixtures."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image


SCRIPT = Path(__file__).with_name('prepare_supplement_candidates.py').resolve()


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / 'base'
        self.pool = self.root / 'pool'
        self.base.mkdir()
        self.pool.mkdir()
        self.manifest = self.root / 'manifest.json'
        self.input = self.pool / 'input.json'
        self.output = self.root / 'result'
        Image.new('RGB', (400, 320), 'red').save(self.base / 'base.png')
        self.manifest.write_text(json.dumps([
            {'image': 'base.png', 'source_group': 'base-scene'}
        ]), encoding='utf-8')

    def candidate(self, ident='new', color='green', **changes):
        Image.new('RGB', (400, 320), color).save(self.pool / f'{ident}.png')
        (self.pool / f'{ident}.txt').write_text('1 0.5 0.5 0.2 0.2\n', encoding='utf-8')
        record = {
            'id': ident, 'image': f'{ident}.png', 'label': f'{ident}.txt',
            'source_url': 'https://example.org/images/original.png',
            'source_page': 'https://example.org/dataset', 'license': 'CC BY 4.0',
            'source_group': 'novel-scene', 'construction_status': 'pending',
            'annotation_status': 'source_annotations', 'tags': [],
        }
        record.update(changes)
        return record

    def run_intake(self, records, limit=2000):
        self.input.write_text(json.dumps(records), encoding='utf-8')
        return subprocess.run([
            sys.executable, str(SCRIPT), '--candidates', str(self.input),
            '--existing-manifest', str(self.manifest), '--existing-root', str(self.base),
            '--output', str(self.output), '--limit', str(limit),
        ], capture_output=True, text=True, encoding='utf-8')

    def read(self, name):
        return json.loads((self.output / name).read_text(encoding='utf-8'))

    def test_existing_and_candidate_pixel_duplicates(self):
        first = self.candidate()
        base_duplicate = self.candidate('base-copy', 'red')
        Image.open(self.base / 'base.png').save(self.pool / 'base-copy.png', compress_level=1)
        candidate_duplicate = self.candidate('new-copy', 'green')
        result = self.run_intake([first, base_duplicate, candidate_duplicate])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read('summary.json')['selected'], 1)
        rejected = self.read('rejected.json')
        self.assertEqual(len(rejected), 2)
        self.assertTrue(any('pixel' in r for r in rejected[0]['reasons']))

    def test_missing_provenance_and_bad_geometry(self):
        records = [self.candidate('missing-url', 'green', source_url=''),
                   self.candidate('bad-label', 'blue')]
        (self.pool / 'bad-label.txt').write_text('0 0.9 0.5 0.8 0.2\n')
        result = self.run_intake(records)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read('summary.json')['selected'], 0)
        self.assertEqual(len(self.read('rejected.json')), 2)

    def test_missing_existing_image_fails_before_output(self):
        self.manifest.write_text('[{"image":"missing.png"}]')
        result = self.run_intake([self.candidate()])
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_not_modified(self):
        self.output.mkdir()
        sentinel = self.output / 'sentinel.txt'
        sentinel.write_text('preserve')
        result = self.run_intake([self.candidate()])
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(sentinel.read_text(), 'preserve')
        self.assertFalse((self.output / 'summary.json').exists())

    def test_limit_deferred_and_conservative_review_flags(self):
        rows = [self.candidate('one', 'green', source_group='base-scene'),
                self.candidate('two', 'blue'), self.candidate('three', 'white')]
        result = self.run_intake(rows, limit=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = self.read('summary.json')
        self.assertEqual((summary['input'], summary['eligible'], summary['selected'],
                          summary['rejected'], summary['limit_deferred']), (3, 3, 1, 0, 2))
        self.assertEqual(summary['status'], 'NOT_READY_FOR_TRAINING')
        selected = self.read('candidates.json')[0]
        self.assertTrue(selected['held_from_clean_evaluation'])
        self.assertFalse(selected['annotation_review_complete'])
        self.assertTrue(selected['acceptance_prohibited'])
        self.assertNotIn('split', selected)

    def test_manifest_output_paths_still_resolve(self):
        result = self.run_intake([self.candidate()])
        self.assertEqual(result.returncode, 0, result.stderr)
        record = self.read('candidates.json')[0]
        for key in ('resolved_image_path', 'resolved_label_path'):
            path = Path(record[key])
            self.assertTrue(path.is_file(), key)

    def test_invalid_url_does_not_pass_provenance_gate(self):
        result = self.run_intake([self.candidate(source_url='https://')])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read('summary.json')['selected'], 0)

    def test_negative_limit_fails_before_output(self):
        result = self.run_intake([self.candidate()], limit=-1)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
