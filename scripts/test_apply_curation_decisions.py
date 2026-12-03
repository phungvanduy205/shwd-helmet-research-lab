import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    'curation', Path(__file__).with_name('apply_curation_decisions.py')
)
curation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curation)


class ReviewLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        boxes = [{'class_id': 1, 'bbox': [0.5, 0.5, 0.2, 0.3]}]
        self.record = {
            'id': 'sample', 'file_sha256': 'a' * 64,
            'label_sha256': 'b' * 64, 'mapped_boxes': boxes,
            'mapped_boxes_sha256': curation.compute_mapped_boxes_sha256(boxes),
            'status': 'NOT_READY_FOR_TRAINING', 'accepted': False,
            'project_split': None, 'pending_visual_review': True,
            'annotation_review_complete': False, 'acceptance_prohibited': True,
        }
        self.row = {k: self.record[k] for k in (
            'id', 'file_sha256', 'label_sha256', 'mapped_boxes_sha256'
        )}
        self.row.update({
            'queue_index': 0, 'decision': 'hold',
            'reviewer_name': 'local-visual-review',
            'reviewed_at': '2026-10-30T12:00:00+07:00',
            'notes': 'Needs review of a distant head.',
            'construction_context': 'PASS', 'annotation_accuracy': 'PENDING',
            'hard_negative': 'PENDING', 'scene_group': 'PENDING',
        })
        self.sequence = 0

    def apply(self, records=None, rows=None, allow=False, raw=None):
        self.sequence += 1
        area = self.root / str(self.sequence)
        area.mkdir()
        queue = area / 'queue.json'
        decisions = area / 'decisions.jsonl'
        queue.write_text(json.dumps(records if records is not None else [self.record]), encoding='utf-8')
        decisions.write_text(raw if raw is not None else ''.join(
            json.dumps(row) + '\n' for row in (rows if rows is not None else [self.row])
        ), encoding='utf-8')
        old_bytes = queue.read_bytes()
        summary = curation.apply_curation_decisions(queue, decisions, area / 'result', allow_accept=allow)
        self.assertEqual(queue.read_bytes(), old_bytes)
        outputs = [json.loads(line) for line in (area / 'result/manifest.jsonl').read_text().splitlines()]
        return summary, outputs, area

    def test_partial_review_does_not_accept_unreviewed(self):
        second = copy.deepcopy(self.record)
        second['id'] = 'other'
        summary, records, _ = self.apply(records=[self.record, second])
        self.assertEqual(summary['counts']['unreviewed_queue_records'], 1)
        self.assertEqual(summary['counts']['accepted'], 0)
        self.assertFalse(records[0]['accepted'])
        self.assertIsNone(records[0]['project_split'])

    def test_each_evidence_mismatch_is_rejected(self):
        for field in ('file_sha256', 'label_sha256', 'mapped_boxes_sha256', 'id'):
            with self.subTest(field=field):
                row = dict(self.row)
                row[field] = 'c' * 64
                with self.assertRaises(ValueError):
                    self.apply(rows=[row])

    def test_changed_boxes_in_queue_invalidate_review(self):
        record = copy.deepcopy(self.record)
        record['mapped_boxes'][0]['class_id'] = 0
        with self.assertRaises(ValueError):
            self.apply(records=[record])

    def test_duplicate_queue_identity_is_rejected(self):
        with self.assertRaises(ValueError):
            self.apply(records=[self.record, self.record])

    def test_duplicate_decision_is_rejected(self):
        with self.assertRaises(ValueError):
            self.apply(rows=[self.row, self.row])

    def test_invalid_indices_are_rejected(self):
        for index in (-1, 1, True, 0.5):
            with self.subTest(index=index):
                with self.assertRaises((TypeError, IndexError)):
                    self.apply(rows=[{**self.row, 'queue_index': index}])

    def test_invalid_decision_and_json_are_rejected(self):
        with self.assertRaises(ValueError):
            self.apply(rows=[{**self.row, 'decision': 'PENDING'}])
        with self.assertRaises(ValueError):
            self.apply(raw='{broken JSON\n')

    def test_review_requires_identity_notes_and_timestamp(self):
        for field, bad in [('reviewer_name', None), ('reviewer_name', 123), ('notes', ''), ('reviewed_at', '2026-10-30T12:00:00'), ('reviewed_at', 'invalid')]:
            with self.subTest(field=field, value=bad):
                with self.assertRaises(ValueError):
                    self.apply(rows=[{**self.row, field: bad}])

    def accepted_row(self):
        return {**self.row, 'decision': 'accept_for_training',
                'construction_context': 'PASS', 'annotation_accuracy': 'PASS',
                'hard_negative': 'PASS', 'scene_group': 'reviewed-scene'}

    def test_acceptance_requires_explicit_opt_in(self):
        with self.assertRaises(ValueError):
            self.apply(rows=[self.accepted_row()])

    def test_acceptance_requires_all_visual_gates(self):
        for field in ('construction_context', 'annotation_accuracy', 'hard_negative', 'scene_group'):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    self.apply(rows=[{**self.accepted_row(), field: 'PENDING'}], allow=True)

    def test_acceptance_requires_timezone(self):
        for value in ('2026-10-30T12:00:00', 1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.apply(rows=[{**self.accepted_row(), 'reviewed_at': value}], allow=True)

    def test_acceptance_updates_flags_without_fabricating_audit(self):
        summary, records, _ = self.apply(rows=[{**self.accepted_row(), 'independent_audit': True}], allow=True)
        out = records[0]
        self.assertEqual(summary['counts']['accepted'], 1)
        self.assertTrue(out['accepted'])
        self.assertTrue(out['annotation_review_complete'])
        self.assertFalse(out['pending_visual_review'])
        self.assertFalse(out['acceptance_prohibited'])
        self.assertFalse(out['scene_independence_asserted'])
        self.assertIsNone(out['project_split'])

    def test_refuses_overwrite_and_preserves_evidence(self):
        summary, _, area = self.apply()
        manifest = area / 'result/manifest.jsonl'
        old_digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        with self.assertRaises(FileExistsError):
            curation.apply_curation_decisions(area / 'queue.json', area / 'decisions.jsonl', area / 'result')
        self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), old_digest)
        self.assertEqual(summary['source_hashes']['queue_sha256'], hashlib.sha256((area / 'queue.json').read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
