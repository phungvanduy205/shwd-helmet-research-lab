"""Unit tests for offline size-stratified CLIP binary crop learner."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

from PIL import Image
from scripts.train_supervised_head import resolve_bounded_path

from scripts.train_stratified_head import (
    SIZE_BINS,
    classify_size_bin,
    select_balanced_threshold,
    select_crops,
    validate_manifest,
)


def _compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _make_dummy_image(path: Path, width: int = 100, height: int = 100, color: tuple[int, int, int] = (128, 128, 128)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (width, height), color)
    im.save(path, format="PNG")
    return _compute_sha256(path.read_bytes())


def _make_dummy_label(path: Path, lines: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return _compute_sha256(path.read_bytes())


class TestTrainStratifiedHead(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_dir = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_size_bin_classification(self) -> None:
        self.assertIsNone(classify_size_bin(4.9))
        self.assertEqual(classify_size_bin(5.0), "[5,16)")
        self.assertEqual(classify_size_bin(15.9), "[5,16)")
        self.assertEqual(classify_size_bin(16.0), "[16,40)")
        self.assertEqual(classify_size_bin(39.9), "[16,40)")
        self.assertEqual(classify_size_bin(40.0), "[40,inf)")
        self.assertEqual(classify_size_bin(120.0), "[40,inf)")

    def test_manifest_wrong_hash_fails(self) -> None:
        manifest_path = self.dataset_dir / "manifest.json"
        manifest_path.write_text("[]", encoding="utf-8")
        wrong_hash = "0" * 64
        with self.assertRaises(ValueError) as ctx:
            validate_manifest(self.dataset_dir, wrong_hash)
        self.assertIn("Manifest SHA256 mismatch", str(ctx.exception))

    def test_malformed_manifest_metadata(self) -> None:
        manifest_path = self.dataset_dir / "manifest.json"
        manifest_path.write_text("[]", encoding="utf-8")
        actual_sha = _compute_sha256(b"[]")

        # Uppercase in expected_sha rejected without normalization
        with self.assertRaises(ValueError):
            validate_manifest(self.dataset_dir, actual_sha.upper())

        # Non-string / bool expected_sha
        with self.assertRaises(ValueError):
            validate_manifest(self.dataset_dir, True)  # type: ignore

        # Invalid row metadata: row id bool or empty
        img_rel = "images/train/t1.png"
        lbl_rel = "labels/train/t1.txt"
        img_sha = _make_dummy_image(self.dataset_dir / img_rel, 100, 100, color=(1, 2, 3))
        lbl_sha = _make_dummy_label(self.dataset_dir / lbl_rel, ["0 0.5 0.5 0.2 0.2"])
        val_img_sha = _make_dummy_image(self.dataset_dir / "images/val/v1.png", 100, 100, color=(4, 5, 6))
        val_lbl_sha = _make_dummy_label(self.dataset_dir / "labels/val/v1.txt", ["1 0.5 0.5 0.2 0.2"])

        bad_manifest = [
            {"id": "", "split": "train", "image": img_rel, "label": lbl_rel, "sha256": img_sha, "label_sha256": lbl_sha, "width": 100, "height": 100},
            {"id": "v1", "split": "val", "image": "images/val/v1.png", "label": "labels/val/v1.txt", "sha256": val_img_sha, "label_sha256": val_lbl_sha, "width": 100, "height": 100},
            {"id": "s1", "split": "test", "image": "images/test/s1.png", "label": "labels/test/s1.txt", "sha256": "2"*64, "label_sha256": "2"*64, "width": 100, "height": 100},
        ]
        m_bytes = json.dumps(bad_manifest).encode("utf-8")
        manifest_path.write_bytes(m_bytes)
        with self.assertRaises(ValueError):
            validate_manifest(self.dataset_dir, _compute_sha256(m_bytes), expected_counts={"train": 1, "val": 1, "test": 1})

        # Bad row width (bool)
        bad_manifest[0]["id"] = "t1"
        bad_manifest[0]["width"] = True  # bool width rejected
        m_bytes = json.dumps(bad_manifest).encode("utf-8")
        manifest_path.write_bytes(m_bytes)
        with self.assertRaises(ValueError):
            validate_manifest(self.dataset_dir, _compute_sha256(m_bytes), expected_counts={"train": 1, "val": 1, "test": 1})

        # Bad sha256 (not 64hex lowercase)
        bad_manifest[0]["width"] = 100
        bad_manifest[2]["sha256"] = "NOT_HEX"
        m_bytes = json.dumps(bad_manifest).encode("utf-8")
        manifest_path.write_bytes(m_bytes)
        with self.assertRaises(ValueError):
            validate_manifest(self.dataset_dir, _compute_sha256(m_bytes), expected_counts={"train": 1, "val": 1, "test": 1})

    def test_invalid_label_fails(self) -> None:
        # Create valid train image and label with invalid tokens
        img_rel = "images/train/t1.png"
        lbl_rel = "labels/train/t1.txt"
        img_sha = _make_dummy_image(self.dataset_dir / img_rel, 100, 100, color=(1, 2, 3))

        # 4 tokens instead of 5
        lbl_sha = _make_dummy_label(self.dataset_dir / lbl_rel, ["0 0.5 0.5 0.2"])
        manifest = [
            {"id": "t1", "split": "train", "image": img_rel, "label": lbl_rel, "sha256": img_sha, "label_sha256": lbl_sha, "width": 100, "height": 100},
            {"id": "v1", "split": "val", "image": "images/val/v1.png", "label": "labels/val/v1.txt", "sha256": "1"*64, "label_sha256": "1"*64, "width": 100, "height": 100},
            {"id": "s1", "split": "test", "image": "images/test/s1.png", "label": "labels/test/s1.txt", "sha256": "2"*64, "label_sha256": "2"*64, "width": 100, "height": 100},
        ]
        manifest_bytes = json.dumps(manifest).encode("utf-8")
        (self.dataset_dir / "manifest.json").write_bytes(manifest_bytes)
        manifest_sha = _compute_sha256(manifest_bytes)

        with self.assertRaises(ValueError) as ctx:
            validate_manifest(self.dataset_dir, manifest_sha, expected_counts={"train": 1, "val": 1, "test": 1})
        self.assertIn("expected 5 tokens", str(ctx.exception))

        # Box out of bounds > 1e-4
        lbl_sha2 = _make_dummy_label(self.dataset_dir / lbl_rel, ["0 0.99 0.5 0.2 0.2"])  # xc+bw/2 = 1.09 > 1.0001
        manifest[0]["label_sha256"] = lbl_sha2
        manifest_bytes2 = json.dumps(manifest).encode("utf-8")
        (self.dataset_dir / "manifest.json").write_bytes(manifest_bytes2)
        manifest_sha2 = _compute_sha256(manifest_bytes2)
        with self.assertRaises(ValueError) as ctx:
            validate_manifest(self.dataset_dir, manifest_sha2, expected_counts={"train": 1, "val": 1, "test": 1})
        self.assertIn("exceed normalized image bounds", str(ctx.exception))

    def test_test_image_label_missing_allowed_unopened(self) -> None:
        # Train and Val files exist on disk, Test files do NOT exist
        img_t = "images/train/t1.png"
        lbl_t = "labels/train/t1.txt"
        img_v = "images/val/v1.png"
        lbl_v = "labels/val/v1.txt"

        sha_img_t = _make_dummy_image(self.dataset_dir / img_t, 100, 100, color=(10, 20, 30))
        sha_lbl_t = _make_dummy_label(self.dataset_dir / lbl_t, ["0 0.5 0.5 0.2 0.2"])
        sha_img_v = _make_dummy_image(self.dataset_dir / img_v, 100, 100, color=(40, 50, 60))
        sha_lbl_v = _make_dummy_label(self.dataset_dir / lbl_v, ["1 0.5 0.5 0.2 0.2"])

        # Test files deliberately omitted from disk
        manifest = [
            {"id": "t1", "split": "train", "image": img_t, "label": lbl_t, "sha256": sha_img_t, "label_sha256": sha_lbl_t, "width": 100, "height": 100},
            {"id": "v1", "split": "val", "image": img_v, "label": lbl_v, "sha256": sha_img_v, "label_sha256": sha_lbl_v, "width": 100, "height": 100},
            {"id": "s1", "split": "test", "image": "images/test/missing.png", "label": "labels/test/missing.txt", "sha256": "a"*64, "label_sha256": "b"*64, "width": 100, "height": 100},
        ]
        manifest_bytes = json.dumps(manifest).encode("utf-8")
        (self.dataset_dir / "manifest.json").write_bytes(manifest_bytes)
        m_sha = _compute_sha256(manifest_bytes)

        # Validation must succeed without raising FileNotFoundError on test/missing.*
        rows = validate_manifest(self.dataset_dir, m_sha, expected_counts={"train": 1, "val": 1, "test": 1})
        self.assertEqual(len(rows), 3)

    def test_cross_split_duplicate_hash_rejected(self) -> None:
        # Create actual train and val image and label files on disk with distinct bytes
        img_t = "images/train/t1.png"
        lbl_t = "labels/train/t1.txt"
        img_v = "images/val/v1.png"
        lbl_v = "labels/val/v1.txt"

        sha_img_t = _make_dummy_image(self.dataset_dir / img_t, 100, 100, color=(1, 2, 3))
        sha_lbl_t = _make_dummy_label(self.dataset_dir / lbl_t, ["0 0.5 0.5 0.2 0.2"])
        sha_img_v = _make_dummy_image(self.dataset_dir / img_v, 100, 100, color=(4, 5, 6))
        sha_lbl_v = _make_dummy_label(self.dataset_dir / lbl_v, ["1 0.5 0.5 0.2 0.2"])

        # 1) Assert cross-split source_group collision rejected
        manifest_grp = [
            {"id": "t1", "split": "train", "image": img_t, "label": lbl_t, "sha256": sha_img_t, "label_sha256": sha_lbl_t, "width": 100, "height": 100, "source_group": "shared_grp"},
            {"id": "v1", "split": "val", "image": img_v, "label": lbl_v, "sha256": sha_img_v, "label_sha256": sha_lbl_v, "width": 100, "height": 100, "source_group": "shared_grp"},
            {"id": "s1", "split": "test", "image": "images/test/s1.png", "label": "labels/test/s1.txt", "sha256": "c"*64, "label_sha256": "3"*64, "width": 100, "height": 100, "source_group": "other_grp"},
        ]
        manifest_bytes = json.dumps(manifest_grp).encode("utf-8")
        (self.dataset_dir / "manifest.json").write_bytes(manifest_bytes)
        m_sha = _compute_sha256(manifest_bytes)

        with self.assertRaises(ValueError) as ctx:
            validate_manifest(self.dataset_dir, m_sha, expected_counts={"train": 1, "val": 1, "test": 1})
        self.assertIn("crosses split boundary", str(ctx.exception))

        # 2) Assert cross-split sha duplicate collision rejected
        manifest_sha = [
            {"id": "t1", "split": "train", "image": img_t, "label": lbl_t, "sha256": sha_img_t, "label_sha256": sha_lbl_t, "width": 100, "height": 100},
            {"id": "v1", "split": "val", "image": img_v, "label": lbl_v, "sha256": sha_img_v, "label_sha256": sha_lbl_v, "width": 100, "height": 100},
            {"id": "s1", "split": "test", "image": "images/test/s1.png", "label": "labels/test/s1.txt", "sha256": sha_img_t, "label_sha256": "3"*64, "width": 100, "height": 100},
        ]
        manifest_bytes2 = json.dumps(manifest_sha).encode("utf-8")
        (self.dataset_dir / "manifest.json").write_bytes(manifest_bytes2)
        m_sha2 = _compute_sha256(manifest_bytes2)

        with self.assertRaises(ValueError) as ctx2:
            validate_manifest(self.dataset_dir, m_sha2, expected_counts={"train": 1, "val": 1, "test": 1})
        self.assertIn("crosses split boundary", str(ctx2.exception))

    def test_deterministic_samples_and_size_bins_balance(self) -> None:
        rows: list[dict[str, Any]] = []

        # Create 8 images for train (4 for class 0, 4 for class 1)
        for i in range(8):
            img_rel = f"images/train/t{i}.png"
            lbl_rel = f"labels/train/t{i}.txt"
            im_path = self.dataset_dir / img_rel
            lb_path = self.dataset_dir / lbl_rel
            img_sha = _make_dummy_image(
                im_path, 200, 200, color=((i * 20 + 1) % 256, (i * 30 + 1) % 256, (i * 40 + 1) % 256)
            )

            lines = []
            if i % 2 == 0:
                lines = [
                    "0 0.1 0.1 0.05 0.05",   # 10px, bin [5,16)
                    "0 0.3 0.3 0.10 0.10",   # 20px, bin [16,40)
                    "0 0.5 0.5 0.15 0.15",   # 30px, bin [16,40)
                    "0 0.4 0.4 0.125 0.125", # 25px, bin [16,40) -> median!
                    "0 0.7 0.7 0.30 0.30",   # 60px, bin [40,inf)
                ]
            else:
                lines = [
                    "1 0.1 0.1 0.05 0.05",
                    "1 0.3 0.3 0.10 0.10",
                    "1 0.7 0.7 0.30 0.30",
                ]
            lbl_sha = _make_dummy_label(lb_path, lines)
            rows.append({
                "id": f"t{i}",
                "split": "train",
                "image": img_rel,
                "label": lbl_rel,
                "sha256": img_sha,
                "label_sha256": lbl_sha,
                "width": 200,
                "height": 200,
            })

        # Create 8 images for val
        for i in range(8):
            img_rel = f"images/val/v{i}.png"
            lbl_rel = f"labels/val/v{i}.txt"
            im_path = self.dataset_dir / img_rel
            lb_path = self.dataset_dir / lbl_rel
            img_sha = _make_dummy_image(
                im_path, 200, 200, color=((i * 20 + 10) % 256, (i * 30 + 10) % 256, (i * 40 + 10) % 256)
            )
            lines = [
                "0 0.2 0.2 0.10 0.10",
                "1 0.6 0.6 0.25 0.25",
            ]
            lbl_sha = _make_dummy_label(lb_path, lines)
            rows.append({
                "id": f"v{i}",
                "split": "val",
                "image": img_rel,
                "label": lbl_rel,
                "sha256": img_sha,
                "label_sha256": lbl_sha,
                "width": 200,
                "height": 200,
            })

        # Add a dummy test row to rows to ensure no test in crops
        rows.append({
            "id": "test_ignored",
            "split": "test",
            "image": "images/test/test.png",
            "label": "labels/test/test.txt",
            "sha256": "f" * 64,
            "label_sha256": "e" * 64,
            "width": 200,
            "height": 200,
        })

        crops = select_crops(rows, self.dataset_dir, train_per_class=6, val_per_class=4, seed=42)

        # Exact per-class balance
        train_crops = crops["train"]
        train_c0 = [c for c in train_crops if c["class_id"] == 0]
        train_c1 = [c for c in train_crops if c["class_id"] == 1]
        self.assertEqual(len(train_c0), len(train_c1))

        # Size bins represented
        train_bins = {c["size_bin"] for c in train_crops}
        self.assertTrue(set(SIZE_BINS).issubset(train_bins))

        # Verify selected source_image and source_label point to existing fixture files on disk
        for split, crop_list in crops.items():
            for c in crop_list:
                self.assertTrue(resolve_bounded_path(self.dataset_dir, c["source_image"]).is_file(), f"File missing: {c['source_image']}")
                self.assertTrue(resolve_bounded_path(self.dataset_dir, c["source_label"]).is_file(), f"File missing: {c['source_label']}")

        # Repeat with same seed: exact determinism
        crops_rep = select_crops(rows, self.dataset_dir, train_per_class=6, val_per_class=4, seed=42)
        self.assertEqual(
            [c["crop_id"] for c in train_crops],
            [c["crop_id"] for c in crops_rep["train"]],
        )

        # No Test in crops
        self.assertNotIn("test", crops)
        for split, crop_list in crops.items():
            for c in crop_list:
                self.assertIn(c["split"], ("train", "val"))

    def test_threshold_selection_oracle(self) -> None:
        probs = [0.05, 0.20, 0.35, 0.45, 0.55, 0.65, 0.80, 0.95]
        labels = [1, 1, 1, 0, 1, 0, 0, 0]

        # Brute-force oracle preserving exact float observed probs
        grid = [round(0.005 * k, 6) for k in range(1, 200)]
        obs = [float(p) for p in probs if 0.0 < float(p) < 1.0]
        candidates = sorted(set(grid + [0.5] + obs))

        oracle_evals = []
        for t in candidates:
            tp = sum(1 for p, y in zip(probs, labels) if y == 0 and p >= t)
            fp = sum(1 for p, y in zip(probs, labels) if y == 1 and p >= t)
            tn = sum(1 for p, y in zip(probs, labels) if y == 1 and p < t)
            fn = sum(1 for p, y in zip(probs, labels) if y == 0 and p < t)

            p0 = tp / (tp + fp) if (tp + fp) > 0 else None
            r0 = tp / (tp + fn) if (tp + fn) > 0 else None
            p1 = tn / (tn + fn) if (tn + fn) > 0 else None
            r1 = tn / (tn + fp) if (tn + fp) > 0 else None

            if p0 is None or r0 is None or p1 is None or r1 is None:
                continue

            min4 = min(p0, r0, p1, r1)
            f1_0 = (2 * p0 * r0) / (p0 + r0) if (p0 + r0) > 0 else 0.0
            f1_1 = (2 * p1 * r1) / (p1 + r1) if (p1 + r1) > 0 else 0.0
            macro_f1 = (f1_0 + f1_1) / 2.0

            oracle_evals.append((
                min4,
                macro_f1,
                -abs(t - 0.5),
                -t,
                t,
                tp, fp, tn, fn,
                p0, r0, p1, r1,
            ))

        oracle_evals.sort(reverse=True)
        best_oracle = oracle_evals[0]

        result = select_balanced_threshold(probs, labels)
        self.assertTrue(result["feasible"])
        self.assertAlmostEqual(result["threshold"], best_oracle[4], places=6)
        self.assertAlmostEqual(result["min4"], best_oracle[0], places=6)
        self.assertAlmostEqual(result["macro_f1"], best_oracle[1], places=6)
        self.assertEqual(result["confusion"]["tp"], best_oracle[5])
        self.assertEqual(result["confusion"]["fp"], best_oracle[6])

    def test_threshold_selection_near_boundary(self) -> None:
        # Near-boundary probabilities around 0.5
        probs = [0.001, 0.499, 0.500, 0.501, 0.999]
        labels = [1, 1, 0, 0, 0]

        grid = [round(0.005 * k, 6) for k in range(1, 200)]
        obs = [float(p) for p in probs if 0.0 < float(p) < 1.0]
        candidates = sorted(set(grid + [0.5] + obs))

        oracle_evals = []
        for t in candidates:
            tp = sum(1 for p, y in zip(probs, labels) if y == 0 and p >= t)
            fp = sum(1 for p, y in zip(probs, labels) if y == 1 and p >= t)
            tn = sum(1 for p, y in zip(probs, labels) if y == 1 and p < t)
            fn = sum(1 for p, y in zip(probs, labels) if y == 0 and p < t)

            p0 = tp / (tp + fp) if (tp + fp) > 0 else None
            r0 = tp / (tp + fn) if (tp + fn) > 0 else None
            p1 = tn / (tn + fn) if (tn + fn) > 0 else None
            r1 = tn / (tn + fp) if (tn + fp) > 0 else None

            if p0 is None or r0 is None or p1 is None or r1 is None:
                continue

            min4 = min(p0, r0, p1, r1)
            f1_0 = (2 * p0 * r0) / (p0 + r0) if (p0 + r0) > 0 else 0.0
            f1_1 = (2 * p1 * r1) / (p1 + r1) if (p1 + r1) > 0 else 0.0
            macro_f1 = (f1_0 + f1_1) / 2.0

            oracle_evals.append((
                min4,
                macro_f1,
                -abs(t - 0.5),
                -t,
                t,
            ))

        oracle_evals.sort(reverse=True)
        best_oracle = oracle_evals[0]

        result = select_balanced_threshold(probs, labels)
        self.assertTrue(result["feasible"])
        self.assertAlmostEqual(result["threshold"], best_oracle[4], places=6)
        self.assertAlmostEqual(result["min4"], best_oracle[0], places=6)

    def test_malformed_labels_probs_rejected(self) -> None:
        # NaN prob
        with self.assertRaises(ValueError):
            select_balanced_threshold([float("nan"), 0.5], [0, 1])

        # Out-of-range prob
        with self.assertRaises(ValueError):
            select_balanced_threshold([1.1, 0.5], [0, 1])

        # Bool in probs
        with self.assertRaises(ValueError):
            select_balanced_threshold([True, 0.5], [0, 1])  # type: ignore

        # Bool in labels
        with self.assertRaises(ValueError):
            select_balanced_threshold([0.3, 0.5], [True, False])  # type: ignore

        # Label out of (0, 1)
        with self.assertRaises(ValueError):
            select_balanced_threshold([0.3, 0.5], [0, 2])

        # Single class only in labels
        with self.assertRaises(ValueError):
            select_balanced_threshold([0.3, 0.5], [0, 0])

        # Length mismatch
        with self.assertRaises(ValueError):
            select_balanced_threshold([0.3], [0, 1])


if __name__ == "__main__":
    unittest.main()
