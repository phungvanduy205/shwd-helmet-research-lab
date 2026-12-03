#!/usr/bin/env python3
"""Unit tests for derived context crop class balance control."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
import unittest

from scripts.prepare_train_context_crops import (
    build_context_crops,
    rank_and_select_crops,
)


def _make_candidate(
    parent_id: str,
    c0: int,
    c1: int,
    retained_targets: int = 1,
    rank_hash: str = "hash_0",
) -> dict:
    return {
        "parent_id": parent_id,
        "class_counts": {0: c0, 1: c1},
        "retained_target_count": retained_targets,
        "rank_hash": rank_hash,
    }


class TestMinedCropBalance(unittest.TestCase):
    def test_none_ratio_matches_default_mining_sort(self) -> None:
        candidates = [
            _make_candidate("p1", 0, 5, retained_targets=2, rank_hash="h1"),
            _make_candidate("p2", 1, 2, retained_targets=1, rank_hash="h2"),
            _make_candidate("p3", 1, 0, retained_targets=3, rank_hash="h3"),
        ]
        res_default = rank_and_select_crops(candidates, limit=3, is_mining=True)
        res_none = rank_and_select_crops(
            candidates, limit=3, is_mining=True, max_derived_nohat_ratio=None
        )
        self.assertEqual(res_default, res_none)

    def test_minority_hat_crops_retained_before_nohat_crowds(self) -> None:
        # 2 hat crops (1 hat each), 5 nohat crops with 10 persons each
        candidates = [
            _make_candidate("hat1", 1, 0, retained_targets=2, rank_hash="h1"),
            _make_candidate("hat2", 1, 0, retained_targets=1, rank_hash="h2"),
            _make_candidate("nohat1", 0, 10, retained_targets=5, rank_hash="nh1"),
            _make_candidate("nohat2", 0, 10, retained_targets=4, rank_hash="nh2"),
        ]
        # Ratio 1.0 allows max 2 * 1.0 = 2 persons.
        # Hat crops have 0 persons, but nohat crops each have 10 persons (> 2).
        selected = rank_and_select_crops(
            candidates, limit=10, is_mining=True, max_derived_nohat_ratio=1.0
        )
        # Only hat crops fit
        self.assertEqual([c["parent_id"] for c in selected], ["hat1", "hat2"])

    def test_budget_cap_at_exact_boundary(self) -> None:
        # 1 hat crop with 2 hats and 0 persons -> budget at ratio 1.5 is 2 * 1.5 = 3 persons
        # nohat1 has 3 persons -> exactly fits (0 + 3 = 3 <= 3)
        # nohat2 has 1 person -> would exceed (3 + 1 = 4 > 3), rejected
        candidates = [
            _make_candidate("hat", 2, 0, retained_targets=2, rank_hash="h"),
            _make_candidate("nohat1", 0, 3, retained_targets=3, rank_hash="nh1"),
            _make_candidate("nohat2", 0, 1, retained_targets=2, rank_hash="nh2"),
        ]
        selected = rank_and_select_crops(
            candidates, limit=5, is_mining=True, max_derived_nohat_ratio=1.5
        )
        self.assertEqual([c["parent_id"] for c in selected], ["hat", "nohat1"])

    def test_oversized_nohat_skipped_allowing_later_smaller(self) -> None:
        # Hat crop: 10 hats, 0 persons. Ratio 1.0 -> budget 10 persons.
        # nohat_large: 12 persons (skipped, 12 > 10)
        # nohat_mid: 6 persons (accepted, 6 <= 10)
        # nohat_small: 3 persons (accepted, 6 + 3 = 9 <= 10)
        candidates = [
            _make_candidate("hat", 10, 0, retained_targets=1, rank_hash="h"),
            _make_candidate("nohat_large", 0, 12, retained_targets=10, rank_hash="nh_lg"),
            _make_candidate("nohat_mid", 0, 6, retained_targets=5, rank_hash="nh_mid"),
            _make_candidate("nohat_small", 0, 3, retained_targets=2, rank_hash="nh_sm"),
        ]
        selected = rank_and_select_crops(
            candidates, limit=5, is_mining=True, max_derived_nohat_ratio=1.0
        )
        self.assertEqual(
            [c["parent_id"] for c in selected], ["hat", "nohat_mid", "nohat_small"]
        )

    def test_nohat_only_pool_gives_empty(self) -> None:
        candidates = [
            _make_candidate("nohat1", 0, 2, retained_targets=3, rank_hash="nh1"),
            _make_candidate("nohat2", 0, 5, retained_targets=2, rank_hash="nh2"),
        ]
        selected = rank_and_select_crops(
            candidates, limit=5, is_mining=True, max_derived_nohat_ratio=2.0
        )
        self.assertEqual(selected, [])

    def test_hat_alone_violates_budget_fails_closed(self) -> None:
        # Hat crop itself has 1 hat and 10 persons.
        # Ratio 2.0 permits max 1 * 2.0 = 2 persons.
        # Hat crop alone exceeds budget -> must raise ValueError.
        candidates = [
            _make_candidate("crowded_hat", 1, 10, retained_targets=1, rank_hash="ch"),
        ]
        with self.assertRaises(ValueError) as ctx:
            rank_and_select_crops(
                candidates, limit=5, is_mining=True, max_derived_nohat_ratio=2.0
            )
        self.assertIn("exceeding budget", str(ctx.exception))

    def test_no_labels_or_inputs_mutated(self) -> None:
        candidates = [
            _make_candidate("hat", 2, 1, retained_targets=2, rank_hash="h"),
            _make_candidate("nohat", 0, 1, retained_targets=1, rank_hash="nh"),
        ]
        orig_copy = copy.deepcopy(candidates)
        _ = rank_and_select_crops(
            candidates, limit=5, is_mining=True, max_derived_nohat_ratio=2.0
        )
        self.assertEqual(candidates, orig_copy)

    def test_deterministic_selection(self) -> None:
        candidates = [
            _make_candidate("hat2", 2, 0, retained_targets=2, rank_hash="b"),
            _make_candidate("hat1", 2, 0, retained_targets=2, rank_hash="a"),
            _make_candidate("nohat1", 0, 1, retained_targets=1, rank_hash="c"),
            _make_candidate("nohat2", 0, 1, retained_targets=1, rank_hash="d"),
        ]
        res1 = rank_and_select_crops(
            candidates, limit=3, is_mining=True, max_derived_nohat_ratio=1.0
        )
        res2 = rank_and_select_crops(
            list(reversed(candidates)), limit=3, is_mining=True, max_derived_nohat_ratio=1.0
        )
        self.assertEqual([c["parent_id"] for c in res1], [c["parent_id"] for c in res2])

    def test_invalid_ratio_rejected(self) -> None:
        candidates = [_make_candidate("hat", 1, 0)]
        bad_ratios = [
            True,
            False,
            0,
            0.0,
            -1.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            "1.5",
            [1.0],
        ]
        for bad in bad_ratios:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    rank_and_select_crops(
                        candidates,
                        limit=5,
                        is_mining=True,
                        max_derived_nohat_ratio=bad,  # type: ignore[arg-type]
                    )

    def test_requested_ratio_without_mining_refused(self) -> None:
        candidates = [_make_candidate("hat", 1, 0)]
        with self.assertRaises(ValueError) as ctx:
            rank_and_select_crops(
                candidates, limit=5, is_mining=False, max_derived_nohat_ratio=1.5
            )
        self.assertIn("only valid in mining mode", str(ctx.exception))

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            with self.assertRaises(ValueError) as ctx2:
                build_context_crops(
                    dataset_dir=tmp_path / "ds",
                    output_dir=tmp_path / "out",
                    mining_dir=None,
                    max_derived_nohat_ratio=1.5,
                )
            self.assertIn("only valid when mining_dir is provided", str(ctx2.exception))


if __name__ == "__main__":
    unittest.main()
