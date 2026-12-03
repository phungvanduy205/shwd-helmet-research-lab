#!/usr/bin/env python3
"""Unit tests for mined target filtering in train context crop generator."""

from __future__ import annotations

import unittest

from scripts.prepare_train_context_crops import find_candidate_crops_for_image


class TestMinedTargetFiltering(unittest.TestCase):
    def setUp(self) -> None:
        self.parent_row = {
            "id": "synthetic_train_0001",
            "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "width": 300,
            "height": 300,
        }

    def _make_box(
        self,
        line_number: int,
        cls: int = 0,
        px_x: float = 150.0,
        px_y: float = 150.0,
        px_w: float = 10.0,
        px_h: float = 10.0,
        img_w: float = 300.0,
        img_h: float = 300.0,
    ) -> dict[str, float | int]:
        return {
            "cls": cls,
            "xc": px_x / img_w,
            "yc": px_y / img_h,
            "w": px_w / img_w,
            "h": px_h / img_h,
            "line_number": line_number,
        }

    def test_none_target_line_numbers_equals_original_full_set(self) -> None:
        raw_boxes = [
            self._make_box(line_number=1, px_x=100.0, px_y=100.0, px_w=8.0, px_h=8.0),
            self._make_box(line_number=2, px_x=200.0, px_y=200.0, px_w=9.0, px_h=9.0),
        ]
        default_crops = find_candidate_crops_for_image(self.parent_row, raw_boxes)
        explicit_none_crops = find_candidate_crops_for_image(
            self.parent_row, raw_boxes, target_line_numbers=None
        )
        self.assertTrue(len(default_crops) > 0)
        self.assertEqual(default_crops, explicit_none_crops)

    def test_empty_set_produces_no_fallback_crops(self) -> None:
        raw_boxes = [
            self._make_box(line_number=1, px_x=150.0, px_y=150.0, px_w=8.0, px_h=8.0),
        ]
        crops = find_candidate_crops_for_image(
            self.parent_row, raw_boxes, target_line_numbers=set()
        )
        self.assertEqual(crops, [])

    def test_select_line21_among_21_coincident_heads_retains_all_boxes_and_filters_before_cap(
        self,
    ) -> None:
        # Create 21 coincident 10x10 small heads at center (150, 150)
        raw_boxes = [
            self._make_box(line_number=i, cls=0 if i % 2 == 0 else 1)
            for i in range(1, 22)
        ]
        self.assertEqual(len(raw_boxes), 21)

        # Select only line 21
        crops = find_candidate_crops_for_image(
            self.parent_row, raw_boxes, target_line_numbers={21}
        )
        self.assertTrue(len(crops) > 0)
        for crop in crops:
            # Only line 21 should be counted as retained target
            self.assertEqual(crop["retained_target_count"], 1)
            # All 21 annotated heads inside window must be kept in retained_boxes
            self.assertEqual(len(crop["retained_boxes"]), 21)

    def test_selecting_only_large_head_yields_no_crops_despite_small_annotations(
        self,
    ) -> None:
        raw_boxes = [
            self._make_box(line_number=1, px_x=150.0, px_y=150.0, px_w=8.0, px_h=8.0),  # small at imgsz 960
            self._make_box(line_number=2, px_x=150.0, px_y=150.0, px_w=200.0, px_h=200.0),  # large
        ]
        # Line 1 alone yields crops
        crops_small = find_candidate_crops_for_image(
            self.parent_row, raw_boxes, target_line_numbers={1}
        )
        self.assertTrue(len(crops_small) > 0)

        # Selecting only line 2 (large) yields no crops
        crops_large = find_candidate_crops_for_image(
            self.parent_row, raw_boxes, target_line_numbers={2}
        )
        self.assertEqual(crops_large, [])

    def test_invalid_target_line_numbers_rejected(self) -> None:
        raw_boxes = [
            self._make_box(line_number=1, px_x=150.0, px_y=150.0, px_w=12.0, px_h=12.0),
            self._make_box(line_number=2, px_x=150.0, px_y=150.0, px_w=12.0, px_h=12.0),
        ]

        bad_inputs = [
            [1],  # not a set
            {True},  # bool
            {False},  # bool
            {0},  # non-positive
            {-1},  # negative
            {"1"},  # non-int
            {1.0},  # float
            {999},  # unknown line number
        ]

        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    find_candidate_crops_for_image(
                        self.parent_row, raw_boxes, target_line_numbers=bad  # type: ignore[arg-type]
                    )


if __name__ == "__main__":
    unittest.main()
