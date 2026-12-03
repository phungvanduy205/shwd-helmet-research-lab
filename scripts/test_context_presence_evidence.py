"""Joining semantic evidence must never invent scores or change admission."""
import copy
import math
import unittest
from unittest.mock import patch

from backend.context_presence_evidence import filter_context_with_evidence


class ContextEvidenceTests(unittest.TestCase):
    def run_gate(self, legacy, learned, proposals):
        with patch('backend.context_presence_evidence.filter_head_regions', side_effect=legacy), \
                patch('backend.context_presence_evidence.filter_learned_regions', side_effect=learned):
            return filter_context_with_evidence(None, proposals, None, None, {}, None)

    def test_real_evidence_decision_and_duplicate_box_identity(self):
        proposals = [{'box': [1, 1, 12, 12], 'classId': 0, 'confidence': .37,
                      'rawConfidence': .37, '_context_presence_join': 'original', 'origin': {'index': n}}
                     for n in range(2)]
        before = copy.deepcopy(proposals)

        def legacy(image, items, *args, **kwargs):
            for n, item in enumerate(items):
                item['headPresence'] = {'method': 'actual-legacy', 'margin': -.025 if n else .015,
                    'similarities': {'head': .2 + n * .1, 'vest': .225}, 'smallDetectorRescue': True}
            items[1]['headPresence']['rejection'] = 'large_body_artifact'
            return [items[0]], [items[1]]

        def learned(image, items, *args, **kwargs):
            for item in items:
                item['headPresence'] = {'method': 'learned', 'pHead': .99, 'threshold': .23,
                                        'profileSha256': 'a' * 64, 'stateSha256': 'b' * 64}
            # Reversed ordering must not match duplicate geometry by its position.
            return items[::-1], []

        accepted, rejected = self.run_gate(legacy, learned, proposals)
        self.assertFalse(rejected)
        self.assertEqual(proposals, before)
        self.assertEqual([i['origin']['index'] for i in accepted], [1, 0])
        hp = accepted[0]['headPresence']
        self.assertEqual(hp['margin'], -.025)
        self.assertEqual(hp['pHead'], .99)
        self.assertEqual(hp['semanticEvidence']['rejection'], 'large_body_artifact')
        self.assertNotIn('rejection', hp)
        self.assertNotIn('smallDetectorRescue', hp)
        self.assertFalse(hp['semanticEvidenceAccepted'])
        self.assertTrue(accepted[1]['headPresence']['smallDetectorRescue'])
        for item in accepted:
            self.assertEqual(item['_context_presence_join'], 'original')
            self.assertNotIn('_context_presence_join_', item)
            self.assertEqual(item['confidence'], .37)
            self.assertEqual(item['rawConfidence'], .37)

    def test_learned_rejection_remains_rejected(self):
        # Case 1: Legacy rejects with 'large_body_artifact', learned rejects with 'learned_head_background'
        def legacy_conflict(image, items, *args, **kwargs):
            items[0]['headPresence'] = {
                'method': 'legacy',
                'margin': -.05,
                'similarities': {'head': .1, 'vest': .2},
                'rejection': 'large_body_artifact',
                'smallDetectorRescue': True,
            }
            return [], items

        def learned_reject(image, items, *args, **kwargs):
            items[0]['headPresence'] = {
                'method': 'learned',
                'pHead': .1,
                'rejection': 'learned_head_background',
            }
            return [], items

        kept, rejected = self.run_gate(legacy_conflict, learned_reject, [{'box': [1, 1, 9, 9]}])
        self.assertFalse(kept)
        hp = rejected[0]['headPresence']
        # Learned rejection reason must be preserved and not overwritten by legacy rejection
        self.assertEqual(hp['rejection'], 'learned_head_background')
        self.assertEqual(hp['semanticEvidence']['rejection'], 'large_body_artifact')
        self.assertNotIn('smallDetectorRescue', hp)

        # Case 2: Legacy accepts with rescue flag, learned rejects with custom rejection
        def legacy_accept(image, items, *args, **kwargs):
            items[0]['headPresence'] = {
                'method': 'legacy',
                'margin': .2,
                'similarities': {'head': .4},
                'smallDetectorRescue': True,
            }
            return items, []

        def learned_custom(image, items, *args, **kwargs):
            items[0]['headPresence'] = {
                'method': 'learned',
                'pHead': .15,
                'rejection': 'learned_custom_artifact',
            }
            return [], items

        kept2, rejected2 = self.run_gate(legacy_accept, learned_custom, [{'box': [1, 1, 9, 9]}])
        self.assertFalse(kept2)
        hp2 = rejected2[0]['headPresence']
        self.assertEqual(hp2['rejection'], 'learned_custom_artifact')
        self.assertNotIn('smallDetectorRescue', hp2)
        self.assertTrue(hp2['semanticEvidenceAccepted'])

        # Case 3: Learned rejects without explicit rejection key -> defaults to 'learned_head_background'
        def learned_no_key(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'method': 'learned', 'pHead': .05}
            return [], items

        kept3, rejected3 = self.run_gate(legacy_accept, learned_no_key, [{'box': [1, 1, 9, 9]}])
        self.assertFalse(kept3)
        self.assertEqual(rejected3[0]['headPresence']['rejection'], 'learned_head_background')

    def test_missing_or_ambiguous_join_fails(self):
        def learned(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'pHead': .99}
            return items, []

        for kind in ('missing', 'duplicate', 'nonfinite'):
            def legacy(image, items, *args, **kwargs):
                items[0]['headPresence'] = {'margin': float('nan') if kind == 'nonfinite' else .1,
                                            'similarities': {'head': .2}}
                return (items * 2 if kind == 'duplicate' else [] if kind == 'missing' else items), []
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.run_gate(legacy, learned, [{'box': [1, 1, 9, 9]}])

    def test_legacy_or_learned_silent_drop_fails(self):
        proposals = [{'box': [1, 1, 10, 10]}, {'box': [20, 20, 30, 30]}]

        # 1. Legacy drops one proposal
        def legacy_drops(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'margin': .1, 'similarities': {'head': .2}}
            return [items[0]], []

        def learned_all(image, items, *args, **kwargs):
            for it in items:
                it['headPresence'] = {'pHead': .8}
            return items, []

        with self.assertRaises(ValueError):
            self.run_gate(legacy_drops, learned_all, proposals)

        # 2. Learned drops one proposal
        def legacy_all(image, items, *args, **kwargs):
            for it in items:
                it['headPresence'] = {'margin': .1, 'similarities': {'head': .2}}
            return items, []

        def learned_drops(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'pHead': .8}
            return [items[0]], []

        with self.assertRaises(ValueError):
            self.run_gate(legacy_all, learned_drops, proposals)

        # 3. Both drop one proposal
        with self.assertRaises(ValueError):
            self.run_gate(legacy_drops, learned_drops, proposals)

    def test_duplicate_learned_index_cross_accepted_rejected_fails(self):
        proposals = [{'box': [1, 1, 10, 10]}]

        def legacy(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'margin': .1, 'similarities': {'head': .2}}
            return items, []

        def learned_cross_dup(image, items, *args, **kwargs):
            it1 = copy.deepcopy(items[0])
            it2 = copy.deepcopy(items[0])
            it1['headPresence'] = {'pHead': .9}
            it2['headPresence'] = {'pHead': .1}
            return [it1], [it2]

        with self.assertRaises(ValueError):
            self.run_gate(legacy, learned_cross_dup, proposals)

    def test_invalid_marker_indices_fail(self):
        proposals = [{'box': [1, 1, 10, 10]}]

        def valid_legacy(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'margin': .1, 'similarities': {'head': .2}}
            return items, []

        def valid_learned(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'pHead': .9}
            return items, []

        for bad_idx in (True, -1, 99, 'bad_idx'):
            marker = '_context_presence_join'

            def legacy_bad_idx(image, items, *args, **kwargs):
                items[0][marker] = bad_idx
                items[0]['headPresence'] = {'margin': .1, 'similarities': {'head': .2}}
                return items, []

            def learned_bad_idx(image, items, *args, **kwargs):
                items[0][marker] = bad_idx
                items[0]['headPresence'] = {'pHead': .9}
                return items, []

            with self.subTest(stage='legacy', bad_idx=bad_idx), self.assertRaises(ValueError):
                self.run_gate(legacy_bad_idx, valid_learned, proposals)

            with self.subTest(stage='learned', bad_idx=bad_idx), self.assertRaises(ValueError):
                self.run_gate(valid_legacy, learned_bad_idx, proposals)

    def test_wrong_output_item_or_filter_type_fails(self):
        proposals = [{'box': [1, 1, 10, 10]}]

        def valid_legacy(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'margin': .1, 'similarities': {'head': .2}}
            return items, []

        def valid_learned(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'pHead': .9}
            return items, []

        # Non-dict item in legacy
        with self.assertRaises(ValueError):
            self.run_gate(lambda im, it, *a, **k: ([123], []), valid_learned, proposals)

        # Non-dict item in learned
        with self.assertRaises(ValueError):
            self.run_gate(valid_legacy, lambda im, it, *a, **k: (['not_a_dict'], []), proposals)

        # Non-sequence return from legacy
        with self.assertRaises(ValueError):
            self.run_gate(lambda im, it, *a, **k: ('not_list', []), valid_learned, proposals)

        # Non-sequence return from learned
        with self.assertRaises(ValueError):
            self.run_gate(valid_legacy, lambda im, it, *a, **k: ([], 'not_list'), proposals)

    def test_nonfinite_or_out_of_range_phead_fails(self):
        proposals = [{'box': [1, 1, 10, 10]}]

        def valid_legacy(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'margin': .1, 'similarities': {'head': .2}}
            return items, []

        for bad_p in (float('nan'), float('inf'), True, -0.01, 1.05):
            def learned_bad_p(image, items, *args, **kwargs):
                items[0]['headPresence'] = {'pHead': bad_p}
                return items, []

            with self.subTest(bad_p=bad_p), self.assertRaises(ValueError):
                self.run_gate(valid_legacy, learned_bad_p, proposals)

    def test_invalid_input_collection_fails(self):
        def valid_legacy(image, items, *args, **kwargs):
            return items, []

        def valid_learned(image, items, *args, **kwargs):
            return items, []

        # Non-sequence proposals
        with self.assertRaises(ValueError):
            self.run_gate(valid_legacy, valid_learned, 123)

        # Non-dict element in proposals
        with self.assertRaises(ValueError):
            self.run_gate(valid_legacy, valid_learned, [{'box': [1, 1, 10, 10]}, 'not_dict'])

    def test_nonfinite_similarities_fails(self):
        proposals = [{'box': [1, 1, 10, 10]}]

        def valid_learned(image, items, *args, **kwargs):
            items[0]['headPresence'] = {'pHead': .9}
            return items, []

        for bad_sim in (float('nan'), float('inf'), True, 'bad'):
            def legacy_bad_sim(image, items, *args, **kwargs):
                items[0]['headPresence'] = {'margin': .1, 'similarities': {'head': bad_sim}}
                return items, []

            with self.subTest(bad_sim=bad_sim), self.assertRaises(ValueError):
                self.run_gate(legacy_bad_sim, valid_learned, proposals)

    def test_empty_proposals_returns_empty_partitions(self):
        def legacy_empty(image, items, *args, **kwargs):
            return [], []

        def learned_empty(image, items, *args, **kwargs):
            return [], []

        accepted, rejected = self.run_gate(legacy_empty, learned_empty, [])
        self.assertEqual(accepted, [])
        self.assertEqual(rejected, [])


if __name__ == '__main__':
    unittest.main()

