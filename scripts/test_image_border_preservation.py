"""Synthetic regression checks; model quality is evaluated separately over HTTP."""
import copy
import math
import unittest

from PIL import Image

from backend.head_proposals import normalize_head_box, merge_head_proposals
from backend.head_cascade import (
    add_mirrored_proposals, associate_with_baseline, refine_clipped_proposals,
    rescue_small_heads,
)


LEFT = [0.3109012544, 38.3640975952, 19.4446430206, 91.0470962524]
RIGHT = [389.7622375488, 39.4435539246, 416.0, 106.1315307617]


class EmptyDetector:
    def predict(self, image, **kwargs):
        return [{'boxes': [], 'classes': [], 'confidences': []}]


def proposal(box, score=.81):
    return {'box': list(box), 'classId': 1, 'rawClassId': 1,
            'confidence': score, 'rawConfidence': score, 'label': 'person',
            'origin': {'region_tag': 'full', 'region_box': [0, 0, 416, 300]}}


class ImageBorderPreservationTests(unittest.TestCase):
    def normalize(self, box, enabled=True):
        return normalize_head_box(box, 416, 300, preserve_image_edge_heads=enabled)

    def test_known_borders_preserve_actual_coordinates_only_when_enabled(self):
        for box in (LEFT, RIGHT):
            with self.subTest(box=box):
                self.assertIsNone(self.normalize(box, False))
                self.assertIsNone(normalize_head_box(box, 416, 300))
                self.assertEqual(self.normalize(box), box)

    def test_interior_and_wrong_axis_do_not_gain_exception(self):
        for box in ([100, 38, 119.134, 91], [100, 0, 119, 53],
                    [0, 100, 100, 130], [100, 100, 200, 130]):
            with self.subTest(box=box):
                self.assertIsNone(self.normalize(box))

    def test_vertical_truncation_is_orientation_aware(self):
        self.assertEqual(self.normalize([100, 0, 155, 20]), [100, 0, 155, 20])
        self.assertEqual(self.normalize([100, 280, 155, 300]), [100, 280, 155, 300])

    def test_boundary_tolerance_and_extreme_shapes_are_bounded(self):
        self.assertIsNotNone(self.normalize([1, 40, 20, 93]))
        for box in ([1.01, 40, 20, 93], [0, 40, 5, 200],
                    [100, 0, 300, 10], [0, 0, 416, 300]):
            with self.subTest(box=box):
                self.assertIsNone(self.normalize(box))

    def test_invalid_boxes_and_option_values(self):
        for box in ([0, 0, math.nan, 40], [0, 0, math.inf, 40],
                    [0, 0, 0, 40], [0, 0, 10], None):
            self.assertIsNone(self.normalize(box))
        for enabled in (1, 0, None, 'on', float('nan')):
            with self.subTest(enabled=enabled), self.assertRaises(ValueError):
                self.normalize(LEFT, enabled)

    def test_preexisting_outside_clipping_keeps_legacy_result(self):
        box = [-15, 30, 10, 80]
        self.assertEqual(self.normalize(box, False), [0, 30, 10, 80])
        self.assertEqual(self.normalize(box), [0, 30, 10, 80])

    def test_merge_nonmutation_confidence_provenance_and_adjacent_heads(self):
        source = [proposal(LEFT), proposal([21, 39, 42, 91]), proposal(LEFT, .6)]
        before = copy.deepcopy(source)
        result = merge_head_proposals(source, min_score=0, image_width=416,
                                      image_height=300, preserve_image_edge_heads=True)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], source[0])
        self.assertEqual(source, before)
        self.assertEqual(len(merge_head_proposals(source, min_score=0)), 1)

    def test_repeated_pipeline_merges_keep_edge_without_new_predictions(self):
        image = Image.new('RGB', (416, 300))
        detector = EmptyDetector()
        source = [proposal(LEFT), proposal(RIGHT)]
        before = copy.deepcopy(source)
        mirrored = add_mirrored_proposals(detector, image, source,
                                         preserve_image_edge_heads=True)
        refined = refine_clipped_proposals(detector, image, mirrored,
                                           preserve_image_edge_heads=True)
        rescued = rescue_small_heads(detector, image, refined,
                                     preserve_image_edge_heads=True)
        final = associate_with_baseline(rescued, [], prefer_candidates=True,
                                        image_width=416, image_height=300,
                                        min_candidate_side=8,
                                        preserve_image_edge_heads=True)
        self.assertEqual([p['box'] for p in final], [LEFT, RIGHT])
        self.assertEqual(source, before)

    def test_exception_applies_only_to_original_full_frame_sources(self):
        for origin in (None, {'region_tag': 'full'},
                       {'region_tag': 'full', 'region_index': 0,
                        'region_box': [0, 0, 416, 300]}):
            source = proposal(LEFT)
            if origin is None:
                source.pop('origin')
            else:
                source['origin'] = origin
            with self.subTest(origin=origin):
                result = merge_head_proposals([source], min_score=0, image_width=416,
                    image_height=300, preserve_image_edge_heads=True)
                self.assertEqual(result, [source])

    def test_tile_mirror_rescue_and_malformed_origins_do_not_gain_exception(self):
        origins = [
            {'region_tag': 'top_left', 'region_box': [0, 0, 200, 180]},
            {'region_tag': 'full', 'region_index': 1},
            {'region_tag': 'full', 'region_box': [0, 0, 200, 180]},
            {'method': 'horizontal_mirror'}, {'method': 'small_head_rescue'},
            {'method': 'highres_corner', 'region_tag': 'full'},
            {'method': 'clipped_edge_refinement'}, [], 'full',
            {}, {'region_tag': 'full', 'method': 'unknown'},
            {'region_tag': 'full', 'region_box': [0, 0, math.nan, 300]},
            {'region_tag': 'full', 'region_box': [False, 0, 416, 300]},
        ]
        for origin in origins:
            with self.subTest(origin=origin):
                source = proposal(LEFT)
                source['origin'] = origin
                before = copy.deepcopy(source)
                self.assertEqual(merge_head_proposals([source], min_score=0, image_width=416,
                    image_height=300, preserve_image_edge_heads=True), [])
                self.assertEqual(source, before)

    def test_crop_metadata_without_origin_cannot_claim_raw_frame(self):
        source = proposal(LEFT)
        source.pop('origin')
        source['region_box'] = [0, 0, 200, 180]
        self.assertEqual(merge_head_proposals([source], min_score=0, image_width=416,
            image_height=300, preserve_image_edge_heads=True), [])

    def test_valid_tile_head_still_passes_source_restriction(self):
        source = proposal([5, 40, 25, 65])
        source['origin'] = {'region_tag': 'top_left', 'region_box': [0, 0, 200, 180]}
        self.assertEqual(merge_head_proposals([source], min_score=0, image_width=416,
            image_height=300, preserve_image_edge_heads=True), [source])

    def test_invalid_cascade_options_fail_before_predictions(self):
        image, detector = Image.new('RGB', (416, 300)), EmptyDetector()
        for fn in (add_mirrored_proposals, refine_clipped_proposals, rescue_small_heads):
            with self.subTest(function=fn.__name__), self.assertRaises(ValueError):
                fn(detector, image, [], preserve_image_edge_heads='on')
        with self.assertRaises(ValueError):
            associate_with_baseline([], [], preserve_image_edge_heads=True)

    def test_baseline_fallback_exception_respects_user_confidence(self):
        for score, expected in ((.2, 0), (.35, 1), (.81, 1)):
            with self.subTest(score=score):
                result = associate_with_baseline([proposal(RIGHT, score)], [],
                    candidate_confidence=.35, min_candidate_side=8, prefer_candidates=True,
                    weak_edge_confidence=.35, image_width=416, image_height=300,
                    preserve_image_edge_heads=True)
                self.assertEqual(len(result), expected)
                if expected:
                    self.assertEqual(result[0]['confidence'], score)

    def test_exception_does_not_admit_narrow_semantic_candidate(self):
        candidate = proposal(LEFT)
        candidate['classification'] = {'pHardhat': .1}
        self.assertEqual(associate_with_baseline([], [candidate],
            candidate_confidence=.35, min_candidate_side=8, prefer_candidates=True,
            image_width=416, image_height=300, preserve_image_edge_heads=True), [])


if __name__ == '__main__':
    unittest.main()
