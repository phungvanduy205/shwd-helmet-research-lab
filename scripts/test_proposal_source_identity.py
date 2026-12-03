"""Source identity must survive duplicate confirmation and subsequent merges."""
import copy
import os
import unittest
from unittest.mock import patch

from backend.head_proposals import merge_head_proposals


class ProposalSourceIdentityTests(unittest.TestCase):
    def test_repeated_merge_keeps_original_full_frame_geometry_and_score(self):
        for nested in (False, True):
            with self.subTest(nested=nested):
                full = {'box': [200., 15., 595., 461.], 'classId': 0,
                        'confidence': .834}
                corner = {'box': ([355., 258., 554., 425.] if nested else [201., 16., 594., 460.]),
                          'classId': 0, 'confidence': .484,
                          'origin': {'method': 'highres_corner', 'region_tag': 'corner_br'}}
                original = copy.deepcopy([full, corner])
                ordinary_tile = {'box': [339., 23., 613., 292.], 'classId': 0,
                                 'confidence': .052,
                                 'origin': {'region_tag': 'top_right', 'region_index': 2}}
                with patch.dict(os.environ, {'SHWD_PRESERVE_PROPOSAL_SOURCE': 'on'}):
                    first = merge_head_proposals([full, corner])
                    second = merge_head_proposals(first + [ordinary_tile])
                self.assertEqual(first[0].get('origin'), full.get('origin'))
                self.assertEqual(second[0]['box'], full['box'])
                self.assertEqual(second[0]['confidence'], full['confidence'])
                self.assertEqual([full, corner], original)

    def test_explicit_full_origin_is_not_relabelled_by_corner_confirmation(self):
        full = {'box': [10., 10., 140., 140.], 'classId': 1, 'confidence': .8,
                'origin': {'region_tag': 'full', 'region_index': 0}}
        tile = {**full, 'confidence': .7,
                'origin': {'method': 'small_head_rescue', 'region_tag': 'corner_tl'}}
        with patch.dict(os.environ, {'SHWD_PRESERVE_PROPOSAL_SOURCE': 'on'}):
            result = merge_head_proposals([full, tile])
        self.assertEqual(result[0]['origin'], full['origin'])

    def test_native_small_head_pipeline_keeps_existing_confirmation_contract(self):
        for side in (16., 40., 72.):
            full = {'box': [10., 10., 10.+side, 10.+side], 'classId': 0, 'confidence': .8}
            tile = {**full, 'confidence': .7, 'origin': {'method': 'small_head_rescue'}}
            with patch.dict(os.environ, {'SHWD_PRESERVE_PROPOSAL_SOURCE': 'off'}):
                before = merge_head_proposals([full, tile])
            with patch.dict(os.environ, {'SHWD_PRESERVE_PROPOSAL_SOURCE': 'on'}):
                after = merge_head_proposals([full, tile])
            self.assertEqual(after, before)


if __name__ == '__main__':
    unittest.main()
