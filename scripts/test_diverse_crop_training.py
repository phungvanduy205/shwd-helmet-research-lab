"""Independently verify scale-matched crop bytes, labels and sampling dose."""
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from scripts.build_diverse_context_crops import build, sha256
from scripts.context_crop_training import verify_context_crops


class DiverseCropTrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.source, self.crops = root / 'source', root / 'crops'
        records = []
        for split, item_id, cls, color in [('train', 'hat', 0, 'red'),
                ('train', 'person', 1, 'blue'), ('val', 'v', 0, 'green'),
                ('test', 't', 1, 'yellow')]:
            image = self.source / 'images' / split / (item_id+'.png')
            label = self.source / 'labels' / split / (item_id+'.txt')
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (500, 300), color).save(image)
            label.write_text(f'{cls} .5 .5 .008 .0133333333\n', encoding='utf-8')
            records.append({'id': item_id, 'split': split, 'width': 500, 'height': 300,
                'image': image.relative_to(self.source).as_posix(),
                'label': label.relative_to(self.source).as_posix(),
                'sha256': sha256(image), 'label_sha256': sha256(label)})
        (self.source / 'manifest.json').write_text(json.dumps(records), encoding='utf-8')
        build(self.source, self.crops, max_crops=2, per_parent=1,
              min_context_fraction=.5, max_crop_projected=24, max_label_ratio=2)
        self.plan = {'datasetManifestSha256': sha256(self.source / 'manifest.json'),
            'baseTrainPaths': [(self.source / r['image']).as_posix()
                              for r in records if r['split'] == 'train']}

    def verify(self):
        try:
            return verify_context_crops(self.crops, self.source, self.plan)
        except KeyError as exc:
            self.fail(f'Diverse crop format is not verified: {exc}')

    def test_complete_pair_validates_and_preserves_all_originals(self):
        result = self.verify()
        self.assertEqual(result['derivedImages'], 2)
        self.assertEqual(result['derivedClassCounts'], {'0': 1, '1': 1})
        self.assertEqual([Path(p).resolve().as_posix() for p in result['trainPaths'][:2]],
                         [Path(p).resolve().as_posix() for p in self.plan['baseTrainPaths']])

    def test_full_label_balance_cannot_be_claimed_only_in_summary(self):
        path = self.crops / 'summary.json'
        summary = json.loads(path.read_text())
        summary['allCropLabelCounts'] = {'0': 100, '1': 1}
        path.write_text(json.dumps(summary))
        with self.assertRaises(ValueError):
            self.verify()

    def test_changed_crop_pixels_rejected_even_if_record_hash_updated(self):
        manifest_path = self.crops / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        row = manifest['records'][0]
        image = self.crops / row['image']
        Image.new('RGB', (250, 150), 'black').save(image, quality=95)
        row['sha256'] = sha256(image)
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            self.verify()

    def test_dropped_original_rejected(self):
        path = self.crops / 'train.txt'
        path.write_text('\n'.join(path.read_text().splitlines()[1:])+'\n')
        with self.assertRaises(ValueError):
            self.verify()

    def test_false_scale_claim_rejected(self):
        manifest_path = self.crops / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['records'][0]['target_crop_projected_min_side_at_960'] = 1
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            self.verify()

    def test_excluded_scene_prefix_stays_in_originals_but_never_gets_extra_crops(self):
        import shutil
        path = self.source / 'manifest.json'
        rows = json.loads(path.read_text())
        person = next(row for row in rows if row['id'] == 'person')
        classroom = {**person, 'id': 'PartA_classroom',
                     'image': 'images/train/PartA_classroom.png',
                     'label': 'labels/train/PartA_classroom.txt'}
        shutil.copy2(self.source / person['image'], self.source / classroom['image'])
        shutil.copy2(self.source / person['label'], self.source / classroom['label'])
        rows.append(classroom)
        path.write_text(json.dumps(rows))
        destination = self.source.parent / 'filtered'
        try:
            build(self.source, destination, max_crops=20, per_parent=2,
                  min_context_fraction=.5, max_crop_projected=24, max_label_ratio=2,
                  exclude_parent_prefixes=('PartA_',))
        except TypeError as exc:
            self.fail(f'Excluded crop source policy is not implemented: {exc}')
        crop_manifest = json.loads((destination / 'manifest.json').read_text())
        self.assertTrue(all(not r['parent_id'].startswith('PartA_') for r in crop_manifest['records']))
        self.assertIn(str(self.source / classroom['image']), (destination / 'train.txt').read_text())


if __name__ == '__main__':
    unittest.main()
