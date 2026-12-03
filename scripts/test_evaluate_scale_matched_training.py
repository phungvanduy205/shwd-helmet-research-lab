"""Do not approve a crop experiment from aggregate metrics or stale weights."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts import evaluate_scale_matched_training as evaluation


class ScaleMatchedEvaluationTests(unittest.TestCase):
    def test_full_http_cohort_cannot_omit_extra_reviewed_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'base.json'
            extra = Path(tmp) / 'extra.json'
            base.write_text(json.dumps({'cases': {'distant-workers': {'image': 'a.jpg'}}}))
            extra.write_text(json.dumps({'cases': {'extra-crowd': {'image': 'b.jpg'}}}))
            combined = evaluation.combined_http_annotations(base, extra)
            self.assertEqual(set(combined['cases']), {'distant-workers', 'extra-crowd'})
            self.assertEqual(combined['cases']['extra-crowd']['image'], 'b.jpg')
            self.assertFalse(combined['independentTest'])

    def test_conflicting_scene_identity_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, extra = Path(tmp) / 'base.json', Path(tmp) / 'extra.json'
            base.write_text(json.dumps({'cases': {'crowd': {'image': 'a.jpg'}}}))
            extra.write_text(json.dumps({'cases': {'crowd': {'image': 'b.jpg'}}}))
            with self.assertRaises(ValueError):
                evaluation.combined_http_annotations(base, extra)

    def test_new_reviewed_scenes_are_retained_alongside_both_old_cohorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ('old.json', 'extra.json', 'fresh.json')]
            for path, name in zip(paths, ('old', 'extra', 'fresh')):
                path.write_text(json.dumps({'cases': {name: {'image': name+'.jpg'}}}))
            combined = evaluation.combined_http_annotations(*paths)
            self.assertEqual(set(combined['cases']), {'old', 'extra', 'fresh'})

    def test_both_http_responses_missing_expected_scene_are_not_a_pass(self):
        def row(name, count, missed):
            return {'case': name, 'contractPassed': True, 'knownNoHatPassed': None,
                    'score': {'correctlyClassifiedReviewedObjects': count,
                              'notCorrectlyClassifiedIds': missed, 'negativeRegionHits': []}}
        before = [row('distant-workers', 3, ['a', 'b', 'c'])]
        after = [row('distant-workers', 6, [])]
        gate = evaluation.complete_http_gate(before, after, {'distant-workers', 'extra-crowd'})
        self.assertFalse(gate['passed'])
        self.assertIn('missing_expected_scenes', gate['reasons'])

    def test_single_class_regression_cannot_hide_behind_average_gain(self):
        before = {'per_class': {'hat': {'precision': .92, 'recall': .89},
                                'person': {'precision': .93, 'recall': .90}}}
        after = {'per_class': {'hat': {'precision': .91, 'recall': .94},
                               'person': {'precision': .95, 'recall': .95}}}
        result = evaluation.compare_raw(before, after)
        self.assertFalse(result['noPerClassRegression'])
        self.assertEqual(result['regressions'], ['hat.precision'])
        self.assertFalse(result['activationApproved'])

    def test_missing_rate_is_not_a_pass(self):
        result = evaluation.compare_raw({'per_class': {}}, {'per_class': {}})
        self.assertIsNone(result['noPerClassRegression'])

    def test_completed_candidate_must_match_both_source_and_saved_weight_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'weights').mkdir()
            weights = run / 'weights/best-balanced.pt'
            weights.write_bytes(b'checkpoint')
            metadata = {'completed': True, 'model': 'yolov8', 'sourceWeightsSha256': 'a'*64,
                        'candidateWeightsSha256': evaluation.sha(weights),
                        'datasetManifestSha256': 'b'*64,
                        'trainingAugmentation': {'cropManifestSha256': 'c'*64}}
            (run / 'data.yaml').write_text('train: train.txt\nval: val\nnames: [hat, person]\n')
            path = run / 'shwd-run.json'
            for change in ({'completed': False}, {'sourceWeightsSha256': 'd'*64},
                           {'candidateWeightsSha256': 'e'*64}, {'model': 'yolo11'},
                           {'trainingAugmentation': {'cropManifestSha256': 'f'*64}}):
                path.write_text(json.dumps({**metadata, **change}))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    evaluation.completed_candidate(run, 'yolov8', 'a'*64, 'b'*64, 'c'*64)
            path.write_text(json.dumps(metadata))
            self.assertEqual(evaluation.completed_candidate(run, 'yolov8', 'a'*64, 'b'*64, 'c'*64), weights)
            (run / 'data.yaml').write_text('train: train.txt\nval: val\ntest: forbidden\n')
            with self.assertRaises(ValueError):
                evaluation.completed_candidate(run, 'yolov8', 'a'*64, 'b'*64, 'c'*64)


if __name__ == '__main__':
    unittest.main()
