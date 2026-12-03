"""Head presence must remove clothing without changing detector scores."""
import copy
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image
import torch

from backend.head_presence import (
    _cache,
    _cache_lock,
    filter_head_regions,
    normalize_features,
    select_head_regions,
)
from backend.head_proposals import extract_head_box
from backend.supervised_head import sanitize_box


class HeadPresenceTests(unittest.TestCase):
    def test_clothing_and_background_are_removed_without_mutation(self):
        proposals = [
            {'box': [10, 10, 30, 35], 'classId': 0, 'confidence': .87},
            {'box': [45, 50, 80, 90], 'classId': 0, 'confidence': .7},
            {'box': [100, 10, 120, 30], 'classId': 1, 'confidence': .4},
        ]
        original = copy.deepcopy(proposals)
        kept, rejected = select_head_regions(proposals, [[.4,.2,.1,.1], [.2,.4,.1,.1], [.2,.1,.3,.1]])
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(rejected), 2)
        self.assertEqual(kept[0]['confidence'], .87)
        self.assertEqual(kept[0]['classId'], 0)
        self.assertEqual(proposals, original)

    def test_adjacent_small_heads_survive_nested_fragment_is_removed(self):
        proposals = [
            {'box': [0, 0, 50, 50], 'confidence': .9},
            {'box': [5, 5, 15, 15], 'confidence': .8},
            {'box': [52, 10, 64, 24], 'confidence': .6},
        ]
        kept, rejected = select_head_regions(proposals, [[.4,.2,.1,.1]] * 3)
        self.assertEqual([p['confidence'] for p in kept], [.9, .6])
        self.assertEqual(rejected[0]['headPresence']['rejection'], 'nested_fragment')

    def test_invalid_evidence_fails_explicitly(self):
        for scores in ([], [[1,2,3]], [[float('nan'),0,0,0]], [[True,0,0,0]]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                select_head_regions([{'box':[0,0,10,10], 'confidence': .8}], scores)

    def test_small_detector_confirmed_head_allows_narrow_negative_margin(self):
        kept, rejected = select_head_regions(
            [{'box': [10, 10, 28, 28], 'classId': 0, 'rawClassId': 0, 'confidence': .55, 'rawConfidence': .55}],
            [[.20, .205, .18, .17]],
        )
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0]['headPresence']['smallDetectorRescue'])
        self.assertEqual(rejected, [])

    def test_small_person_with_weak_margin_is_preserved(self):
        kept, rejected = select_head_regions(
            [{
                'box': [100, 100, 118, 120],
                'classId': 1,
                'rawClassId': 1,
                'confidence': .18,
                'rawConfidence': .18,
            }],
            [[.20, .205, .19, .17]],
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(rejected, [])
        self.assertTrue(kept[0]['headPresence']['smallPersonRescue'])
        self.assertEqual(kept[0]['classId'], 1)

    def test_small_person_rescue_does_not_admit_background_dominated_crop(self):
        kept, rejected = select_head_regions(
            [{
                'box': [100, 100, 118, 120],
                'classId': 1,
                'rawClassId': 1,
                'confidence': .18,
                'rawConfidence': .18,
            }],
            [[.18, .20, .19, .24]],
        )
        self.assertEqual(kept, [])
        self.assertEqual(len(rejected), 1)

    def test_small_rescue_with_strong_semantics_allows_tiny_negative_margin(self):
        kept, rejected = select_head_regions(
            [{
                'box': [388, 220, 406, 243],
                'classId': 0,
                'rawClassId': 0,
                'confidence': .24,
                'rawConfidence': .24,
                'origin': {'method': 'small_head_rescue'},
                'classification': {'pHardhat': .639},
            }],
            [[.225, .218, .243, .224]],
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(rejected, [])
        self.assertTrue(kept[0]['headPresence']['smallRescueStrongSemantics'])

    def test_small_rescue_strong_semantics_does_not_admit_mirror_or_weak_candidate(self):
        kept, rejected = select_head_regions(
            [{
                'box': [128, 103, 137, 112],
                'classId': 0,
                'rawClassId': 0,
                'confidence': .18,
                'rawConfidence': .18,
                'origin': {'method': 'horizontal_mirror'},
                'classification': {'pHardhat': .587},
            }],
            [[.222, .204, .237, .211]],
        )
        self.assertEqual(kept, [])
        self.assertEqual(rejected[0]['headPresence'].get('smallRescueStrongSemantics'), None)

    def test_large_low_margin_vest_region_is_rejected(self):
        kept, rejected = select_head_regions(
            [{'box': [20, 20, 100, 100], 'classId': 0, 'confidence': .8}],
            [[.30, .30, .34, .20]],
        )
        self.assertEqual(kept, [])
        self.assertEqual(rejected[0]['headPresence']['rejection'], 'large_body_artifact')

    def test_semantically_confirmed_detector_hat_survives_body_overlap_guard(self):
        kept, rejected = select_head_regions(
            [{
                'box': [120, 80, 168, 126],
                'classId': 0,
                'rawClassId': 0,
                'confidence': .76,
                'rawConfidence': .76,
                'classification': {'pHardhat': .86},
            }],
            [[.250, .242, .244, .246]],
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(rejected, [])

    def test_strong_highres_small_head_is_not_lower_body_artifact(self):
        proposals = [
            {
                'box': [180, 87, 191, 100],
                'classId': 0,
                'rawClassId': 0,
                'confidence': .52,
                'origin': {'method': 'highres_corner'},
            },
            {
                'box': [182, 110, 195, 123],
                'classId': 0,
                'rawClassId': 0,
                'confidence': .56,
                'origin': {'method': 'small_head_rescue'},
            },
        ]
        scores = [
            [.244, .223, .241, .224],
            [.269, .220, .250, .242],
        ]
        kept, rejected = select_head_regions(proposals, scores)
        self.assertEqual(len(kept), 2)
        self.assertEqual(rejected, [])

    def test_weak_lower_body_candidate_is_still_rejected(self):
        proposals = [
            {
                'box': [321, 153, 344, 176],
                'classId': 0,
                'confidence': .82,
            },
            {
                'box': [309, 195, 323, 209],
                'classId': 0,
                'confidence': .16,
                'origin': {'method': 'small_head_rescue'},
            },
        ]
        scores = [
            [.265, .234, .240, .236],
            [.264, .231, .250, .235],
        ]
        kept, rejected = select_head_regions(proposals, scores)
        self.assertEqual(len(kept), 1)
        self.assertEqual(rejected[0]['headPresence']['rejection'], 'lower_body_artifact')

    def test_rescue_candidate_with_limb_evidence_is_rejected_as_lower_body_artifact(self):
        proposals = [
            {
                'box': [180, 87, 191, 100],
                'classId': 0,
                'rawClassId': 0,
                'confidence': .52,
                'origin': {'method': 'highres_corner'},
            },
            {
                'box': [182, 110, 195, 123],
                'classId': 0,
                'rawClassId': 0,
                'confidence': .56,
                'origin': {'method': 'small_head_rescue'},
            },
        ]
        scores = [
            [.244, .223, .241, .224],
            [.249, .220, .240, .252],
        ]
        kept, rejected = select_head_regions(proposals, scores)
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]['headPresence']['rejection'], 'lower_body_artifact')

    def test_strong_small_hat_is_not_rejected_as_lower_body_artifact(self):
        proposals = [
            {
                'box': [180, 87, 191, 100],
                'classId': 0,
                'rawClassId': 0,
                'confidence': .52,
                'origin': {'method': 'highres_corner'},
                'classification': {'pHardhat': .80},
            },
            {
                'box': [201, 121, 215, 136],
                'classId': 0,
                'rawClassId': 0,
                'confidence': .11,
                'origin': {'method': 'small_head_rescue'},
                'classification': {'pHardhat': .79},
            },
        ]
        scores = [
            [.244, .223, .241, .224],
            [.266, .227, .246, .238],
        ]
        kept, rejected = select_head_regions(proposals, scores)
        self.assertEqual(len(kept), 2)
        self.assertEqual(rejected, [])

    def test_zero_or_nonfinite_features_are_not_used(self):
        for features in (torch.zeros(2,4), torch.tensor([[float('nan'),1.]]), torch.tensor([[float('inf'),1.]])):
            with self.assertRaises(ValueError):
                normalize_features(features)
        self.assertTrue(torch.allclose(normalize_features(torch.tensor([[3.,4.]])), torch.tensor([[.6,.8]])))

    def test_filter_head_regions_uses_classifier_head_crop_and_drops_invalid(self):
        image = Image.new('RGB', (200, 200), color=(128, 128, 128))
        tall_box = [20, 20, 60, 140]
        proposals = [
            {'box': list(tall_box), 'confidence': 0.85, 'classId': 0},
            {'box': None, 'confidence': 0.7, 'classId': 0},
            {'box': [float('nan'), 10, 50, 50], 'confidence': 0.6, 'classId': 0},
            {'box': [10, 10, 10, 10], 'confidence': 0.5, 'classId': 0},
        ]
        original = copy.deepcopy(proposals)

        captured_crops = []
        def mock_preprocess(crop):
            captured_crops.append(crop)
            return torch.zeros(3, 224, 224)

        mock_encoder = MagicMock()
        mock_encoder.encode_image.return_value = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

        key = (id(mock_encoder), 'cpu')
        with _cache_lock:
            _cache[key] = torch.eye(4)
        try:
            with patch('backend.head_presence._get_clip_module'):
                kept, rejected = filter_head_regions(
                    image, proposals, mock_encoder, mock_preprocess, root=None, device='cpu'
                )
        finally:
            with _cache_lock:
                _cache.pop(key, None)

        sanitized = sanitize_box(tall_box, image.width, image.height, min_side=1, crop_expansion=0)
        expected_head_box = sanitize_box(
            extract_head_box(sanitized), image.width, image.height, min_side=1, crop_expansion=0
        )
        expected_crop = image.crop(expected_head_box).convert('RGB')
        untrimmed_crop = image.crop(sanitized).convert('RGB')

        self.assertEqual(len(captured_crops), 1)
        self.assertEqual(captured_crops[0].size, expected_crop.size)
        self.assertEqual(captured_crops[0].tobytes(), expected_crop.tobytes())
        self.assertNotEqual(captured_crops[0].size, untrimmed_crop.size)

        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]['box'], tall_box)
        self.assertEqual(kept[0]['confidence'], 0.85)
        self.assertEqual(kept[0]['classId'], 0)
        self.assertEqual(proposals, original)

    def test_small_raw_hat_candidate_survives_body_artifact_guard(self):
        # Held-out 000194 trace candidate: rawClassId=0, side=27.2 px,
        # rawConfidence=0.160, margin=+0.009 was previously rejected as
        # large_body_artifact before reaching the industrial verifier.
        proposals = [
            {
                'box': [100.0, 100.0, 127.2, 128.0],
                'classId': 0,
                'rawClassId': 0,
                'confidence': 0.16,
                'rawConfidence': 0.16,
            }
        ]
        # head=0.248, vest=0.239, background=0.230, limb=0.238
        # margin = 0.248 - 0.239 = +0.009
        scores = [[0.248, 0.239, 0.230, 0.238]]
        kept, rejected = select_head_regions(proposals, scores)
        self.assertEqual(len(kept), 1)
        self.assertEqual(rejected, [])
        self.assertTrue(kept[0]['headPresence'].get('smallDetectorHatProtected'))
        self.assertNotIn('rejection', kept[0]['headPresence'])

    def test_small_body_artifact_candidate_remains_rejected(self):
        # A small clothing/vest candidate with rawClassId=0 and side=27.2 px
        # where vest similarity exceeds head similarity (negative margin)
        # must remain rejected as large_body_artifact.
        proposals = [
            {
                'box': [100.0, 100.0, 127.2, 128.0],
                'classId': 0,
                'rawClassId': 0,
                'confidence': 0.16,
                'rawConfidence': 0.16,
            }
        ]
        # head=0.230, vest=0.245, background=0.220, limb=0.235
        # margin = 0.230 - 0.245 = -0.015
        scores = [[0.230, 0.245, 0.220, 0.235]]
        kept, rejected = select_head_regions(proposals, scores)
        self.assertEqual(kept, [])
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]['headPresence']['rejection'], 'large_body_artifact')
        self.assertFalse(rejected[0]['headPresence'].get('smallDetectorHatProtected', False))

    def test_small_weak_confidence_candidate_remains_rejected(self):
        # A candidate with confidence below bounded range (0.05 < 0.08)
        # must remain rejected even if box is small and margin is positive.
        proposals = [
            {
                'box': [100.0, 100.0, 127.2, 128.0],
                'classId': 0,
                'rawClassId': 0,
                'confidence': 0.05,
                'rawConfidence': 0.05,
            }
        ]
        # head=0.248, vest=0.239, background=0.230, limb=0.238
        # margin = +0.009
        scores = [[0.248, 0.239, 0.230, 0.238]]
        kept, rejected = select_head_regions(proposals, scores)
        self.assertEqual(kept, [])
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]['headPresence']['rejection'], 'large_body_artifact')
        self.assertFalse(rejected[0]['headPresence'].get('smallDetectorHatProtected', False))


if __name__ == '__main__':
    unittest.main()

