"""Check source annotation conversion without changing source or existing dataset."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

SCRIPT = Path(__file__).with_name('prepare_gdut_intake_pool.py').resolve()


class GdutIntakeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'extracted/Annotations').mkdir(parents=True)
        (self.root / 'extracted/JPEGImages').mkdir(parents=True)
        self.manifest = self.root / 'existing.json'
        self.manifest.write_text('[{"id":"old-record"}]')
        self.output = self.root / 'output'

    def source(self, stem='00001', name='red', difficult=0, truncated=0):
        Image.new('RGB', (400, 320), 'white').save(self.root / f'extracted/JPEGImages/{stem}.jpg')
        xml = ('<annotation><size><width>400</width><height>320</height></size>'
               f'<object><name>{name}</name><difficult>{difficult}</difficult>'
               f'<truncated>{truncated}</truncated><bndbox><xmin>1</xmin><ymin>1</ymin>'
               '<xmax>100</xmax><ymax>80</ymax></bndbox></object></annotation>')
        (self.root / f'extracted/Annotations/{stem}.xml').write_text(xml)

    def run_pool(self):
        return subprocess.run([
            sys.executable, str(SCRIPT), '--source', str(self.root),
            '--existing-manifest', str(self.manifest), '--output', str(self.output)
        ], capture_output=True, text=True, encoding='utf-8')

    def read(self, name):
        return json.loads((self.output / name).read_text(encoding='utf-8'))

    def test_voc_geometry_and_binary_mapping(self):
        self.source()
        self.source('00002', 'none')
        result = self.run_pool()
        self.assertEqual(result.returncode, 0, result.stderr)
        candidates = self.read('candidates-input.json')
        self.assertEqual(len(candidates), 2)
        for record, cls in zip(candidates, (0, 1)):
            tokens = Path(record['label']).read_text().split()
            self.assertEqual(tokens[0], str(cls))
            self.assertEqual(list(map(float, tokens[1:])), [0.125, 0.125, 0.25, 0.25])
            self.assertEqual(record['construction_status'], 'pending')
            self.assertNotIn('split', record)
            self.assertEqual(len(record['source_annotation_sha256']), 64)

    def test_unknown_and_difficult_records_are_held_out(self):
        self.source('00001', 'motorcycle')
        self.source('00002', 'red', difficult=1)
        self.source('00003', 'blue', truncated=1)
        result = self.run_pool()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read('candidates-input.json'), [])
        self.assertEqual(self.read('summary.json')['rejected'], 3)

    def test_existing_ids_skipped(self):
        self.source()
        self.manifest.write_text('[{"id":"gdut_00001"}]')
        result = self.run_pool()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read('summary.json')['skipped_existing'], 1)
        self.assertEqual(self.read('candidates-input.json'), [])

    def test_refuses_existing_output(self):
        self.output.mkdir()
        result = self.run_pool()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_empty_manifest_refused(self):
        self.manifest.write_text('[]')
        result = self.run_pool()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
