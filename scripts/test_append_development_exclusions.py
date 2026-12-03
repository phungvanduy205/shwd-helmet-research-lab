"""Exercise development-photo rejection using real renamed/re-encoded input images."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, PngImagePlugin

from scripts.append_reviewed_supplement import (
    build, compute_decoded_rgb_hash, compute_file_sha256,
    load_development_exclusions, parse_args, reject_development_overlap,
)
from scripts.test_append_reviewed_supplement import (
    _create_base_fixture, _create_reviewed_fixture,
)


class TestExclusionRegistry(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.registry = self.root / 'exclusions.json'
        self.row = dict(id='development_a', source_filename='006289_jpg.rf.old.jpg',
                        source_aliases=['source_alias_a'], file_sha256='a'*64,
                        pixel_sha256='b'*64, keep_outside_train_val_test=True)

    def write(self, value):
        self.registry.write_text(json.dumps(value), encoding='utf-8')

    def test_all_four_overlap_signals_and_aliases(self):
        self.write(dict(schema_version=1, records=[self.row]))
        index, receipt = load_development_exclusions(self.registry)
        self.assertEqual(receipt['sha256'], compute_file_sha256(self.registry))
        cases = [
            ({'id': 'DEVELOPMENT_A'}, 'c'*64, 'd'*64, 'id/source alias'),
            ({'id': 'renamed', 'source_aliases': ['source_alias_a']}, 'c'*64, 'd'*64, 'id/source alias'),
            ({'id': 'renamed', 'provenance': {'source_id': '006289_jpg.rf.new.png'}}, 'c'*64, 'd'*64, 'source filename group'),
            ({'id': 'renamed'}, 'a'*64, 'd'*64, 'image bytes'),
            ({'id': 'renamed'}, 'c'*64, 'b'*64, 'decoded RGB pixels'),
        ]
        for row, file_sha, rgb_sha, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                reject_development_overlap(row, file_sha, rgb_sha, index)
        reject_development_overlap({'id': 'other'}, 'c'*64, 'd'*64, index)

    def test_malformed_registry_fails_closed(self):
        cases = [[], {}, {'schema_version': 2, 'records': [self.row]},
                 {'schema_version': 1, 'records': []}]
        for updates in [dict(keep_outside_train_val_test=False), dict(file_sha256='wrong'),
                        dict(source_aliases='not-a-list'), dict(id='')]:
            cases.append(dict(schema_version=1, records=[{**self.row, **updates}]))
        for registry in cases:
            self.write(registry)
            with self.subTest(registry=registry), self.assertRaises(ValueError):
                load_development_exclusions(self.registry)

    def test_missing_registry_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            load_development_exclusions(self.registry)

    def test_cli_defaults_to_project_registry(self):
        args = parse_args(['--base', 'base', '--reviewed', 'reviewed', '--output', 'out',
                           '--expected-base-sha', 'a'*64])
        self.assertTrue(Path(args.exclusions).is_file())


class TestExclusionAppendIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base, self.sources = self.root/'base', self.root/'sources'
        self.base.mkdir()
        self.sources.mkdir()
        self.base_sha, _ = _create_base_fixture(self.base)
        self.reviewed_path, self.reviewed = _create_reviewed_fixture(self.sources)
        self.output = self.root/'output'
        self.registry = self.root/'exclusions.json'
        self.first = self.reviewed['records'][0]

    def registry_row(self, **fields):
        row = dict(id='development_only_other_id', keep_outside_train_val_test=True, **fields)
        self.registry.write_text(json.dumps(dict(schema_version=1, records=[row])), encoding='utf-8')

    def run_build(self):
        self.reviewed_path.write_text(json.dumps(self.reviewed), encoding='utf-8')
        return build(self.base, self.reviewed_path, self.output, self.base_sha,
                     exclusions=self.registry)

    def assert_rejected_without_output(self, reason):
        before = {str(p): compute_file_sha256(p) for folder in (self.base, self.sources)
                  for p in folder.rglob('*') if p.is_file() and p != self.reviewed_path}
        with self.assertRaisesRegex(ValueError, reason):
            self.run_build()
        self.assertFalse(self.output.exists())
        self.assertEqual(before, {p: compute_file_sha256(Path(p)) for p in before})

    def test_reject_id_in_validation_split(self):
        target = next(r for r in self.reviewed['records'] if r['split'] == 'val')
        self.registry_row(source_aliases=[target['id']])
        self.assert_rejected_without_output('id/source alias')

    def test_reject_different_encoding_in_test_by_actual_rgb(self):
        target = next(r for r in self.reviewed['records'] if r['split'] == 'test')
        path = Path(target['source_image'])
        original_sha = compute_file_sha256(path)
        rgb_sha, _, _ = compute_decoded_rgb_hash(path, 16, 16)
        self.registry_row(pixel_sha256=rgb_sha)
        with Image.open(path) as source:
            image = source.convert('RGB')
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text('reencoded', 'different file bytes with identical pixels')
        image.save(path, pnginfo=metadata)
        target['id'] = 'completely_renamed'
        target['sha256'] = compute_file_sha256(path)
        target['pixel_sha256'] = 'f'*64  # Claimed metadata cannot override decoded input.
        self.assertNotEqual(target['sha256'], original_sha)
        self.assert_rejected_without_output('decoded RGB pixels')

    def test_reject_source_catalog_canonical_pixels_after_rename_and_reencoding(self):
        target = next(r for r in self.reviewed['records'] if r['split'] == 'test')
        path = Path(target['source_image'])
        with Image.open(path) as source:
            image = source.convert('RGB')
        canonical = hashlib.sha256(b'16x16_RGB:' + image.tobytes()).hexdigest()
        legacy, _, _ = compute_decoded_rgb_hash(path, 16, 16)
        self.assertNotEqual(canonical, legacy)
        self.registry_row(pixel_sha256=canonical)
        original_sha = target['sha256']
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text('reencoded', 'catalog canonical pixel hash must survive this')
        image.save(path, pnginfo=metadata)
        target['id'] = 'renamed_development_test_image'
        target['source_filename'] = 'unrelated_filename.png'
        target['provenance']['source_id'] = 'unrelated_source'
        target['pixel_sha256'] = 'f'*64
        target['sha256'] = compute_file_sha256(path)
        self.assertNotEqual(target['sha256'], original_sha)
        self.assert_rejected_without_output('decoded RGB pixels')

    def test_reject_renamed_train_by_actual_bytes(self):
        self.registry_row(file_sha256=self.first['sha256'])
        self.first['id'] = 'renamed_train'
        self.first['provenance']['source_id'] = 'unrelated_declared_source'
        self.assert_rejected_without_output('image bytes')

    def test_reject_reencoded_source_filename_group(self):
        self.registry_row(source_filename='known_jpg.rf.original.jpg')
        self.first['provenance']['source_id'] = 'known_jpg.rf.changed.png'
        self.assert_rejected_without_output('source filename group')

    def test_valid_append_pins_registry_without_certifying_quality(self):
        self.registry_row(file_sha256='a'*64)
        summary = self.run_build()
        self.assertEqual(summary['totalImages'], 40)
        receipt = summary['developmentExclusions']
        self.assertEqual(receipt['sha256'], compute_file_sha256(self.registry))
        self.assertFalse(receipt['sceneIndependenceExhaustive'])
        audit = json.loads((self.output/'audit.json').read_text())
        self.assertEqual(audit['developmentExclusions'], receipt)
        self.assertEqual(audit['state'], 'pending_independent_audit')


if __name__ == '__main__':
    unittest.main()
