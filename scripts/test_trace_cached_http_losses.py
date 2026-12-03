import unittest

from scripts.trace_cached_http_losses import (
    loss_reason, localization_matches, transitions, validate_catalog_identity,
)


class CachedLossTraceTests(unittest.TestCase):
    def test_localization_is_one_to_one_and_score_ordered(self):
        gt = [{'id': 1, 'bbox': [0, 0, 10, 10]}]
        predictions = [dict(orig_idx=0, score=.6, category_id=1, bbox=[0, 0, 10, 10]),
                       dict(orig_idx=1, score=.9, category_id=2, bbox=[0, 0, 10, 10])]
        self.assertEqual(localization_matches(gt, predictions), {1: predictions[1]})

    def test_localization_ties_are_deterministic(self):
        gt = [{'id': 2, 'bbox': [0, 0, 10, 10]}, {'id': 1, 'bbox': [0, 0, 10, 10]}]
        prediction = dict(orig_idx=0, score=.6, category_id=1, bbox=[0, 0, 10, 10])
        self.assertEqual(set(localization_matches(gt, [prediction])), {1})

    def test_reasons_are_observed_not_invented(self):
        self.assertEqual(loss_reason(None), 'no_final_localization_stage_unknown')
        self.assertEqual(loss_reason({'verification': {'reason': 'non_industrial_helmet'}}),
                         'final_verification:non_industrial_helmet')
        self.assertEqual(loss_reason({'classification': {'predictedName': 'person'}}),
                         'final_classifier:person')
        self.assertEqual(loss_reason({}), 'final_downgrade_stage_unknown')

    def test_transitions_partition_gt_without_net_count_shortcut(self):
        before = {1: {'class_matched': True}, 2: {'class_matched': False},
                  3: {'class_matched': True}, 4: {'class_matched': False}}
        after = {1: {'class_matched': False}, 2: {'class_matched': True},
                 3: {'class_matched': True}, 4: {'class_matched': False}}
        self.assertEqual(transitions([1, 2, 3, 4], before, after),
                         {'kept_correct': [3], 'lost_correct': [1],
                          'gained_correct': [2], 'still_incorrect': [4]})

    def test_source_catalog_requires_both_image_and_label_bytes_and_multiplicity(self):
        frozen = [dict(split='val', sha256='image', label_sha256='label')]
        validate_catalog_identity(frozen, [dict(frozen[0], image='different-name.JPG')])
        for records in ([], frozen + frozen, [dict(frozen[0], label_sha256='changed')],
                        [dict(frozen[0], split='test')]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                validate_catalog_identity(frozen, records)


if __name__ == '__main__':
    unittest.main()
