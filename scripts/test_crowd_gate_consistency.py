"""Crowd filtering preserves separate heads and rejects known body artifacts."""
import copy
import unittest

from backend.head_cascade import (
    _dedupe_selected_candidates,
    _is_genuine_large_body_anchor as cascade_anchor,
    _suppress_lower_body_artifacts,
)
from backend.head_presence import (
    _is_genuine_large_body_anchor as presence_anchor,
    select_head_regions,
)


class CrowdGateConsistencyTests(unittest.TestCase):
    def test_anchor_helpers_agree_on_source_geometry(self):
        cases = [
            ({'box': [0, 0, 60, 60]}, True),
            ({'box': [0, 0, 60, 60], 'classification': {'cropStrategy': 'head-aspect-focus'}}, False),
            ({'box': [0, 0, 60, 60], 'classification': {'cropStrategy': 'large-upper-body-head-focus'}}, True),
            ({'box': [0, 0, 20, 20], 'classification': {'cropStrategy': 'large-upper-body-head-focus'}}, False),
            ({'box': [0, 0, 60, 60], 'classification': {'cropStrategy': 'large-upper-body-head-focus', 'sourceBox': [0, 0, 20, 20]}}, False),
            ({'box': [0, 0, 20, 20], 'classification': {'cropStrategy': 'large-upper-body-head-focus', 'sourceBox': [0, 0, 80, 150]}}, True),
            ({'box': [0, 0, float('nan'), 60]}, False),
        ]
        for candidate, expected in cases:
            with self.subTest(candidate=candidate):
                self.assertEqual(cascade_anchor(candidate), expected)
                self.assertEqual(presence_anchor(candidate), expected)

    def test_disjoint_mixed_class_heads_below_focused_head_survive(self):
        candidates = [
            {'box': [0, 0, 60, 60], 'classId': 0, 'confidence': .9,
             'classification': {'cropStrategy': 'head-aspect-focus'}},
            {'box': [15, 70, 35, 90], 'classId': 1, 'confidence': .6},
            {'box': [40, 75, 56, 91], 'classId': 0, 'confidence': .5},
        ]
        original = copy.deepcopy(candidates)
        self.assertEqual(_suppress_lower_body_artifacts(candidates), candidates)
        self.assertEqual(candidates, original)

    def test_stale_focus_tag_on_small_source_does_not_suppress_neighbor(self):
        candidates = [
            {'box': [0, 0, 25, 25], 'classId': 0, 'confidence': .9,
             'classification': {'cropStrategy': 'large-upper-body-head-focus', 'sourceBox': [0, 0, 25, 25]}},
            {'box': [5, 28, 20, 43], 'classId': 1, 'confidence': .5},
        ]
        self.assertEqual(_suppress_lower_body_artifacts(candidates), candidates)

    def test_genuine_body_anchor_rejects_limb_evidence(self):
        candidates = [
            {'box': [0, 0, 60, 60], 'classId': 0, 'confidence': .9,
             'classification': {'cropStrategy': 'large-upper-body-head-focus', 'sourceBox': [0, 0, 80, 220]}},
            {'box': [15, 105, 35, 125], 'classId': 0, 'confidence': .6,
             'headPresence': {'margin': -.1, 'similarities': {'head': .2, 'limb': .4, 'vest': .3}}},
        ]
        self.assertEqual(_suppress_lower_body_artifacts(candidates), candidates[:1])

    def test_small_frame_person_rescue_is_accepted_without_mutation(self):
        candidate = {'box': [10, 10, 66, 66], 'classId': 1, 'rawClassId': 1,
                     'confidence': .3, 'rawConfidence': .3, 'classification': {'pHardhat': .2}}
        original = copy.deepcopy(candidate)
        kept, rejected = select_head_regions([candidate], [[.30, .315, .29, .29]])
        self.assertEqual(rejected, [])
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0]['headPresence']['smallFramePersonRescue'])
        self.assertEqual(kept[0]['confidence'], .3)
        self.assertEqual(kept[0]['classId'], 1)
        self.assertEqual(candidate, original)

    def test_rescue_does_not_accept_clothing_background_or_limbs(self):
        candidate = {'box': [10, 10, 66, 66], 'classId': 1, 'confidence': .3}
        for evidence in ([.2, .5, .1, .1], [.2, .1, .5, .1], [.2, .1, .1, .5]):
            with self.subTest(evidence=evidence):
                kept, rejected = select_head_regions([candidate], [evidence])
                self.assertEqual(kept, [])
                self.assertEqual(len(rejected), 1)

    def test_malformed_classes_and_boxes_are_rejected_by_presence(self):
        invalid = [
            {'classId': float('inf')}, {'rawClassId': float('inf')},
            {'classId': .5}, {'classId': True}, {'classId': 'bad'},
            {'box': [0, 0, float('nan'), 20]}, {'confidence': float('nan')},
        ]
        for changes in invalid:
            candidate = {'box': [0, 0, 20, 20], 'classId': 0, 'confidence': .8, **changes}
            with self.subTest(changes=changes):
                kept, rejected = select_head_regions([candidate], [[.4, .2, .1, .1]])
                self.assertEqual(kept, [])
                self.assertEqual(len(rejected), 1)
                _suppress_lower_body_artifacts([candidate])

    def test_duplicate_and_nested_boxes_are_deduplicated(self):
        candidates = [
            {'box': [0, 0, 30, 30], 'confidence': .9},
            {'box': [0, 0, 30, 30], 'confidence': .8},
            {'box': [5, 5, 20, 20], 'confidence': .7},
            {'box': [40, 0, 60, 20], 'confidence': .6},
        ]
        original = copy.deepcopy(candidates)
        result = _dedupe_selected_candidates(candidates)
        self.assertEqual([c['confidence'] for c in result], [.9, .6])
        self.assertEqual(candidates, original)


if __name__ == '__main__':
    unittest.main()
