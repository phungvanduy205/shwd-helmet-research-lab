"""Exercise real revision lineage before append-only dataset expansion."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.append_reviewed_supplement import build
from scripts.prepare_semantic_label_revision import prepare_semantic_label_revision
from scripts.test_append_reviewed_supplement import _create_base_fixture, _create_reviewed_fixture


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AppendRevisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = self.root / 'datasets/base'
        self.base.mkdir(parents=True)
        base_sha, rows = _create_base_fixture(self.base)
        (self.root / 'source').mkdir()
        self.reviewed, _ = _create_reviewed_fixture(self.root / 'source')
        row = rows[0]
        patch = self.root / 'review.json'
        patch.write_text(json.dumps(dict(version=1, sourceManifestSha256=base_sha,
            reviewAuthority='coordinator_visual_review', reviewState='candidate', changes=[dict(
                imageId=row['id'], lineNumber=1, expectedOldClass=0, newClass=1,
                sourceImageSha256=row['sha256'], sourceLabelSha256=row['label_sha256'],
                reason='Synthetic class correction', reviewEvidence='Synthetic test fixture')])))
        self.revision = self.root / 'datasets/revised'
        prepare_semantic_label_revision(self.base, patch, self.revision, root=self.root)
        self.revision_sha = sha(self.revision / 'manifest.json')
        (self.revision / 'summary.json').write_text(json.dumps(dict(
            complete=True, manifestSha=self.revision_sha, totalImages=20,
            counts={'train': 14, 'val': 3, 'test': 3})))
        self.output = self.root / 'datasets/expanded'

    def run_build(self, **kwargs):
        return build(self.revision, self.reviewed, self.output,
                     self.revision_sha, **kwargs)

    def test_missing_audit_stays_rejected_without_explicit_lineage(self):
        with self.assertRaisesRegex(ValueError, 'audit.json not found'):
            self.run_build()
        self.assertFalse(self.output.exists())

    def test_real_revision_expands_and_preserves_all_base_bytes(self):
        self.output = self.root / 'datasets/expanded_v15_append20_candidate'
        before = {str(p.relative_to(self.revision)): sha(p)
                  for p in self.revision.rglob('*') if p.is_file()}
        summary = self.run_build(revision_baseline=self.base)
        self.assertEqual(summary['totalImages'], 40)
        self.assertEqual(summary['counts'], {'train': 28, 'val': 6, 'test': 6})
        rows = json.loads((self.revision / 'manifest.json').read_text())
        expanded = json.loads((self.output / 'manifest.json').read_text())
        self.assertEqual(expanded[:len(rows)], rows)
        for row in rows:
            for field in ('image', 'label'):
                self.assertEqual((self.output / row[field]).read_bytes(),
                                 (self.revision / row[field]).read_bytes())
        self.assertEqual(before, {str(p.relative_to(self.revision)): sha(p)
                                 for p in self.revision.rglob('*') if p.is_file()})
        self.assertFalse((self.revision / 'audit.json').exists())
        audit = json.loads((self.output / 'audit.json').read_text())
        self.assertEqual(audit['state'], 'pending_independent_audit')
        self.assertFalse(audit['baseRevisionLineage']['semanticAnnotationCertification'])
        metadata = json.loads((self.output / 'metadata.json').read_text())
        self.assertEqual(metadata['version'], 'v15')

    def test_corrupted_frozen_label_fails_before_creating_output(self):
        rows = json.loads((self.revision / 'manifest.json').read_text())
        row = next(r for r in rows if r['split'] == 'val')
        (self.revision / row['label']).write_text('0 0.5 0.5 0.1 0.1\n')
        with self.assertRaises(ValueError):
            self.run_build(revision_baseline=self.base)
        self.assertFalse(self.output.exists())

    def test_unlisted_training_bbox_edit_fails(self):
        rows = json.loads((self.revision / 'manifest.json').read_text())
        row = rows[0]
        label = self.revision / row['label']
        label.write_text(label.read_text().replace('0.2 0.2', '0.3 0.3', 1))
        row['label_sha256'] = sha(label)
        manifest = self.revision / 'manifest.json'
        manifest.write_text(json.dumps(rows))
        self.revision_sha = sha(manifest)
        summary_path = self.revision / 'summary.json'
        summary = json.loads(summary_path.read_text())
        summary['manifestSha'] = self.revision_sha
        summary_path.write_text(json.dumps(summary))
        with self.assertRaises(ValueError):
            self.run_build(revision_baseline=self.base)
        self.assertFalse(self.output.exists())

    def test_unverified_original_baseline_fails(self):
        audit_path = self.base / 'audit.json'
        audit = json.loads(audit_path.read_text())
        audit['state'] = 'pending_independent_audit'
        audit_path.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError, "state must be 'passed'"):
            self.run_build(revision_baseline=self.base)
        self.assertFalse(self.output.exists())

    def test_explicit_lineage_does_not_bypass_existing_failed_audit(self):
        (self.revision / 'audit.json').write_text(json.dumps(dict(
            state='failed', manifestSha=self.revision_sha)))
        with self.assertRaisesRegex(ValueError, 'without audit.json'):
            self.run_build(revision_baseline=self.base)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
