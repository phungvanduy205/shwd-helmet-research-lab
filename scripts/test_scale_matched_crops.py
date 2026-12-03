"""Scale and full-label balance must hold after selecting whole crop records."""
import collections
import copy
import unittest

from scripts.build_diverse_context_crops import enclosing_crop, select_diverse


def proposal(parent, cls, counts, target=0):
    return {"parent_id": parent, "source_group": parent, "target_class": cls,
            "target_index": target, "rectangle": [0, 0, 200, 200],
            "crop_label_counts": counts}


class ScaleMatchedCropsTests(unittest.TestCase):
    def select(self, pool, **kwargs):
        try:
            return select_diverse(pool, **kwargs)
        except TypeError as exc:
            self.fail(f"Full-label balancing is not implemented: {exc}")

    def test_balancing_counts_all_context_labels_not_just_selected_targets(self):
        pool = [proposal("hat", 0, {"0": 2, "1": 0}),
                proposal("crowd", 1, {"0": 0, "1": 12}),
                proposal("person", 1, {"0": 0, "1": 2})]
        selected = self.select(pool, limit=4, max_label_ratio=1.5)
        self.assertEqual({p["parent_id"] for p in selected}, {"hat", "person"})
        self.assertEqual(pool[1]["crop_label_counts"]["1"], 12)

    def test_balance_checked_after_target_quota_trimming(self):
        pool = [proposal("h1", 0, {"0": 1, "1": 0}),
                proposal("h2", 0, {"0": 20, "1": 0}),
                proposal("p1", 1, {"0": 0, "1": 20})]
        selected = self.select(pool, limit=6, max_label_ratio=1.5)
        totals = collections.Counter()
        for item in selected:
            totals.update(item["crop_label_counts"])
        self.assertTrue(totals["1"] <= 1.5 * totals["0"])

    def test_deterministic_balancing_does_not_mutate_pool(self):
        pool = [proposal("h", 0, {"0": 2, "1": 0}),
                proposal("p", 1, {"0": 0, "1": 2})]
        original = copy.deepcopy(pool)
        first = self.select(pool, limit=2, max_label_ratio=1.5)
        self.assertEqual(first, self.select(list(reversed(pool)), limit=2, max_label_ratio=1.5))
        self.assertEqual(original, pool)

    def test_invalid_ratios_and_missing_counts_fail_closed(self):
        pool = [proposal("h", 0, {"0": 1, "1": 0})]
        for ratio in (True, 0, -1, float("nan"), float("inf")):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                self.select(pool, limit=2, max_label_ratio=ratio)
        pool[0].pop("crop_label_counts")
        with self.assertRaises(ValueError):
            self.select(pool, limit=2, max_label_ratio=1.5)

    def test_wide_context_keeps_tiny_target_small_and_neighbor_complete(self):
        boxes = [(0, 495, 295, 505, 305), (1, 748, 290, 765, 315)]
        try:
            rect = enclosing_crop(boxes, 0, 1000, 600, min_context_fraction=.5)
        except TypeError as exc:
            self.fail(f"Scale-matched context is not implemented: {exc}")
        self.assertGreaterEqual(rect[2] - rect[0], 500)
        self.assertLessEqual(10 * 960 / max(rect[2]-rect[0], rect[3]-rect[1]), 19.2)
        self.assertGreaterEqual(rect[2], 765)

    def test_training_configuration_exposes_only_train_and_val(self):
        from pathlib import Path
        import tempfile
        from scripts import train_balanced_v11
        factory = getattr(train_balanced_v11, 'training_configuration', None)
        self.assertTrue(callable(factory), 'Train-only configuration factory is missing')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / 'crop-train.txt'
            (root / 'frozen' / 'images' / 'val').mkdir(parents=True)
            train.write_text('x.jpg\n')
            config = factory(train, root / 'frozen')
        self.assertEqual(set(config), {'train', 'val', 'names', 'nc'})
        self.assertEqual(config['val'], (root / 'frozen/images/val').as_posix())
        self.assertEqual(config['train'], train.resolve().as_posix())


if __name__ == "__main__":
    unittest.main()
