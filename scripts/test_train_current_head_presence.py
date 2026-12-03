"""Unit tests for offline learned head-vs-background crop learner."""
from __future__ import annotations

import hashlib
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any

from unittest.mock import patch

import torch
from PIL import Image

from scripts.train_current_head_presence import (
    intersects_box,
    main,
    select_head_presence_crops,
    select_head_presence_threshold,
)
from scripts.train_supervised_head import encode_split_crops
from backend.supervised_head import yolo_to_xyxy
from scripts.train_supervised_head import encode_split_crops


def _compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _make_dummy_image(
    path: Path,
    width: int = 200,
    height: int = 200,
    color: tuple[int, int, int] = (128, 128, 128),
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (width, height), color)
    im.save(path, format="PNG")
    return _compute_sha256(path.read_bytes())


def _make_dummy_label(path: Path, lines: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return _compute_sha256(path.read_bytes())


class TestTrainCurrentHeadPresence(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_dir = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _integration_rows(self) -> list[dict[str, Any]]:
        rows = []
        for split in ("train", "val"):
            for index in range(3):
                image_rel = f"images/{split}/integration{index}.png"
                label_rel = f"labels/{split}/integration{index}.txt"
                rows.append({
                    "id": f"{split}_integration{index}", "split": split,
                    "image": image_rel, "label": label_rel,
                    "width": 320, "height": 240,
                    "sha256": _make_dummy_image(self.dataset_dir / image_rel, 320, 240,
                                                 (40 + index, 80 if split == "train" else 90, 120)),
                    "label_sha256": _make_dummy_label(self.dataset_dir / label_rel,
                        ["0 0.2 0.2 0.051 0.061", "1 0.7 0.6 0.13 0.17"]),
                })
        return rows

    def test_sampler_to_real_pixel_encoder_uses_dataset_relative_paths(self) -> None:
        rows = self._integration_rows()
        crops = select_head_presence_crops(rows, self.dataset_dir, 2, 2, seed=42)["train"]
        observed = []

        def preprocess(crop):
            observed.append((crop.size, crop.tobytes()))
            return torch.zeros(3, 2, 2)

        class Encoder:
            def encode_image(self, tensors):
                return torch.ones(len(tensors), 512)

        features, labels, _ = encode_split_crops(
            crops, self.dataset_dir, Encoder(), preprocess, "cpu", batch_size=2)
        self.assertEqual(tuple(features.shape), (4, 512))
        self.assertEqual(labels.tolist(), [crop["class_id"] for crop in crops])
        self.assertTrue(torch.allclose(features.norm(dim=-1), torch.ones(4)))
        for crop, actual in zip(crops, observed):
            self.assertFalse(Path(crop["source_image"]).is_absolute())
            with Image.open(self.dataset_dir / crop["source_image"]) as image:
                expected = image.convert("RGB").crop(tuple(crop["crop_box"]))
            self.assertEqual(actual, (expected.size, expected.tobytes()))

    def test_fractional_negative_rounding_preserves_actual_four_pixel_clearance(self) -> None:
        rows = self._integration_rows()

        class NoShuffle(random.Random):
            def shuffle(self, values):
                pass

        with patch("scripts.train_current_head_presence.random.Random", NoShuffle):
            sampled = select_head_presence_crops(rows, self.dataset_dir, 2, 2, seed=42)
        by_id = {row["id"]: row for row in rows}
        for crops in sampled.values():
            for crop in crops:
                if crop["class_id"] != 1:
                    continue
                row = by_id[crop["image_id"]]
                for line in (self.dataset_dir / row["label"]).read_text().splitlines():
                    _, xc, yc, bw, bh = map(float, line.split())
                    gt = yolo_to_xyxy(xc, yc, bw, bh, row["width"], row["height"])
                    self.assertFalse(intersects_box(crop["crop_box"], gt, padding=4))
                box = crop["crop_box"]
                self.assertEqual(crop["shorter_side"], min(box[2] - box[0], box[3] - box[1]))

    def test_selection_only_and_invalid_manifest_have_bounded_side_effects(self) -> None:
        rows = self._integration_rows()
        manifest = self.dataset_dir / "manifest.json"
        manifest.write_bytes(b"[]")
        manifest_sha = _compute_sha256(manifest.read_bytes())
        output = self.dataset_dir / "runs" / "selection"
        args = ["--dataset", str(self.dataset_dir), "--expected-manifest-sha256", manifest_sha,
                "--output", str(output), "--train-per-class", "2", "--val-per-class", "2",
                "--selection-only"]
        with patch("scripts.train_current_head_presence.ROOT", self.dataset_dir), \
                patch("scripts.train_current_head_presence.validate_manifest", return_value=rows), \
                patch("scripts.train_current_head_presence.load_clip_encoder") as encoder:
            self.assertEqual(main(args), 0)
            encoder.assert_not_called()
        selection = json.loads((output / "selection.json").read_text())
        self.assertEqual(selection["digests"]["source_manifest_sha256"], manifest_sha)
        self.assertEqual(selection["digests"]["crop_manifest_sha256"],
                         _compute_sha256((output / "selected-crops.jsonl").read_bytes()))
        self.assertEqual(selection["actual_crop_counts"]["train"]["heads"], 2)
        self.assertEqual(json.loads((output / "progress.json").read_text())["phase"], "selection_complete")
        self.assertFalse((output / "train-features.pt").exists())
        invalid_output = self.dataset_dir / "runs" / "invalid"
        invalid_args = list(args)
        invalid_args[invalid_args.index("--output") + 1] = str(invalid_output)
        with patch("scripts.train_current_head_presence.ROOT", self.dataset_dir), \
                patch("scripts.train_current_head_presence.validate_manifest", side_effect=ValueError("bad manifest")), \
                patch("scripts.train_current_head_presence.load_clip_encoder") as encoder:
            with self.assertRaisesRegex(ValueError, "bad manifest"):
                main(invalid_args)
            encoder.assert_not_called()
        self.assertFalse(invalid_output.exists())

    def test_intersects_box_padding(self) -> None:
        # gt box [10, 10, 30, 30]
        gt = [10.0, 10.0, 30.0, 30.0]

        # cand box within 4px padding in x: [32, 10, 50, 30] -> dist is 2px < 4px -> intersects
        cand_touch = [32.0, 10.0, 50.0, 30.0]
        self.assertTrue(intersects_box(cand_touch, gt, padding=4.0))

        # cand box exactly 4px away in x: [34, 10, 50, 30] -> dist is 4px -> does NOT intersect
        cand_disjoint = [34.0, 10.0, 50.0, 30.0]
        self.assertFalse(intersects_box(cand_disjoint, gt, padding=4.0))

        # cand box completely overlapping
        cand_overlap = [15.0, 15.0, 25.0, 25.0]
        self.assertTrue(intersects_box(cand_overlap, gt, padding=4.0))

    def test_negative_no_intersection_and_image_boundary(self) -> None:
        # Create image with GT heads
        img_rel = "images/train/t0.png"
        lbl_rel = "labels/train/t0.txt"
        im_path = self.dataset_dir / img_rel
        lb_path = self.dataset_dir / lbl_rel
        img_sha = _make_dummy_image(im_path, 300, 300, color=(10, 20, 30))

        # Two heads
        lines = [
            "0 0.2 0.2 0.1 0.1",   # xc=60, yc=60, bw=30, bh=30 -> [45, 45, 75, 75]
            "1 0.7 0.7 0.15 0.15", # xc=210, yc=210, bw=45, bh=45 -> [187.5, 187.5, 232.5, 232.5]
        ]
        lbl_sha = _make_dummy_label(lb_path, lines)

        rows = [{
            "id": "t0",
            "split": "train",
            "image": img_rel,
            "label": lbl_rel,
            "sha256": img_sha,
            "label_sha256": lbl_sha,
            "width": 300,
            "height": 300,
        }]

        # Add more images to meet quota
        for i in range(1, 6):
            i_img = f"images/train/t{i}.png"
            i_lbl = f"labels/train/t{i}.txt"
            i_sha = _make_dummy_image(self.dataset_dir / i_img, 300, 300, color=((i * 40) % 256, 50, 60))
            l_sha = _make_dummy_label(self.dataset_dir / i_lbl, ["0 0.5 0.5 0.1 0.1"])
            rows.append({
                "id": f"t{i}",
                "split": "train",
                "image": i_img,
                "label": i_lbl,
                "sha256": i_sha,
                "label_sha256": l_sha,
                "width": 300,
                "height": 300,
            })

        # Add val rows
        for i in range(6):
            v_img = f"images/val/v{i}.png"
            v_lbl = f"labels/val/v{i}.txt"
            v_sha = _make_dummy_image(self.dataset_dir / v_img, 300, 300, color=(70, (i * 40) % 256, 80))
            vl_sha = _make_dummy_label(self.dataset_dir / v_lbl, ["1 0.4 0.4 0.1 0.1"])
            rows.append({
                "id": f"v{i}",
                "split": "val",
                "image": v_img,
                "label": v_lbl,
                "sha256": v_sha,
                "label_sha256": vl_sha,
                "width": 300,
                "height": 300,
            })

        crops = select_head_presence_crops(rows, self.dataset_dir, train_per_class=4, val_per_class=4, seed=42)

        gt_boxes_t0 = [[45.0, 45.0, 75.0, 75.0], [187.5, 187.5, 232.5, 232.5]]

        for c in crops["train"]:
            if c["class_id"] == 1 and c["image_id"] == "t0":
                box = c["box"]
                # Must be inside image bounds
                self.assertGreaterEqual(box[0], 0.0)
                self.assertGreaterEqual(box[1], 0.0)
                self.assertLessEqual(box[2], 300.0)
                self.assertLessEqual(box[3], 300.0)
                self.assertGreaterEqual(box[2] - box[0], 5.0)
                self.assertGreaterEqual(box[3] - box[1], 5.0)

                # Must not intersect any GT head with 4px padding
                for gt in gt_boxes_t0:
                    self.assertFalse(
                        intersects_box(box, gt, padding=4.0),
                        f"Negative box {box} intersects GT box {gt} with 4px padding",
                    )

    def test_both_gt_labels_positive(self) -> None:
        # Create images with class 0 (hardhat) and class 1 (nonhardhat)
        rows: list[dict[str, Any]] = []
        for i in range(6):
            img_rel = f"images/train/t{i}.png"
            lbl_rel = f"labels/train/t{i}.txt"
            im_sha = _make_dummy_image(self.dataset_dir / img_rel, 200, 200, color=((i * 30) % 256, 10, 20))
            lb_sha = _make_dummy_label(
                self.dataset_dir / lbl_rel,
                ["0 0.3 0.3 0.15 0.15", "1 0.7 0.7 0.15 0.15"],
            )
            rows.append({
                "id": f"t{i}",
                "split": "train",
                "image": img_rel,
                "label": lbl_rel,
                "sha256": im_sha,
                "label_sha256": lb_sha,
                "width": 200,
                "height": 200,
            })
            v_img = f"images/val/v{i}.png"
            v_lbl = f"labels/val/v{i}.txt"
            v_sha = _make_dummy_image(self.dataset_dir / v_img, 200, 200, color=((i * 30) % 256, 80, 90))
            vlb_sha = _make_dummy_label(
                self.dataset_dir / v_lbl,
                ["0 0.3 0.3 0.15 0.15", "1 0.7 0.7 0.15 0.15"],
            )
            rows.append({
                "id": f"v{i}",
                "split": "val",
                "image": v_img,
                "label": v_lbl,
                "sha256": v_sha,
                "label_sha256": vlb_sha,
                "width": 200,
                "height": 200,
            })

        crops = select_head_presence_crops(rows, self.dataset_dir, train_per_class=4, val_per_class=4, seed=42)

        # In head presence, all heads (from both class 0 and 1) have class_id == 0
        train_heads = [c for c in crops["train"] if c["class_id"] == 0]
        self.assertEqual(len(train_heads), 4)
        for h in train_heads:
            self.assertEqual(h["label"], 0)
            self.assertIn(h["gt_class"], (0, 1))
            self.assertEqual(h["source"], "annotated_head")

        train_negs = [c for c in crops["train"] if c["class_id"] == 1]
        self.assertEqual(len(train_negs), 4)
        for n in train_negs:
            self.assertEqual(n["label"], 1)
            self.assertIsNone(n["gt_class"])
            self.assertEqual(n["source"], "head_excluded_background")

    def test_deterministic_stratification_and_counts(self) -> None:
        rows: list[dict[str, Any]] = []
        for i in range(8):
            img_rel = f"images/train/t{i}.png"
            lbl_rel = f"labels/train/t{i}.txt"
            im_sha = _make_dummy_image(self.dataset_dir / img_rel, 200, 200, color=((i * 25) % 256, 100, 120))
            lines = [
                "0 0.2 0.2 0.05 0.05",   # 10px -> bin [5,16)
                "0 0.5 0.5 0.125 0.125", # 25px -> bin [16,40)
                "1 0.8 0.8 0.25 0.25",   # 50px -> bin [40,inf)
            ]
            lb_sha = _make_dummy_label(self.dataset_dir / lbl_rel, lines)
            rows.append({
                "id": f"t{i}",
                "split": "train",
                "image": img_rel,
                "label": lbl_rel,
                "sha256": im_sha,
                "label_sha256": lb_sha,
                "width": 200,
                "height": 200,
            })
            v_img = f"images/val/v{i}.png"
            v_lbl = f"labels/val/v{i}.txt"
            v_sha = _make_dummy_image(self.dataset_dir / v_img, 200, 200, color=(140, (i * 25) % 256, 160))
            vlb_sha = _make_dummy_label(self.dataset_dir / v_lbl, lines)
            rows.append({
                "id": f"v{i}",
                "split": "val",
                "image": v_img,
                "label": v_lbl,
                "sha256": v_sha,
                "label_sha256": vlb_sha,
                "width": 200,
                "height": 200,
            })

        crops1 = select_head_presence_crops(rows, self.dataset_dir, train_per_class=6, val_per_class=6, seed=42)
        crops2 = select_head_presence_crops(rows, self.dataset_dir, train_per_class=6, val_per_class=6, seed=42)

        # Exact determinism
        self.assertEqual(
            [c["crop_id"] for c in crops1["train"]],
            [c["crop_id"] for c in crops2["train"]],
        )

        # Exact per-class balance
        train_h = [c for c in crops1["train"] if c["class_id"] == 0]
        train_n = [c for c in crops1["train"] if c["class_id"] == 1]
        self.assertEqual(len(train_h), 6)
        self.assertEqual(len(train_n), 6)

        # Source paths point to real files relative to dataset
        for c in crops1["train"]:
            self.assertTrue((self.dataset_dir / c["source_image"]).is_file())
            self.assertTrue((self.dataset_dir / c["source_label"]).is_file())

    def test_no_test_reads(self) -> None:
        rows: list[dict[str, Any]] = []
        for i in range(6):
            t_img = f"images/train/t{i}.png"
            t_lbl = f"labels/train/t{i}.txt"
            t_sha = _make_dummy_image(self.dataset_dir / t_img, 150, 150, color=(i * 10, 20, 30))
            tl_sha = _make_dummy_label(self.dataset_dir / t_lbl, ["0 0.5 0.5 0.2 0.2"])
            rows.append({
                "id": f"t{i}",
                "split": "train",
                "image": t_img,
                "label": t_lbl,
                "sha256": t_sha,
                "label_sha256": tl_sha,
                "width": 150,
                "height": 150,
            })
            v_img = f"images/val/v{i}.png"
            v_lbl = f"labels/val/v{i}.txt"
            v_sha = _make_dummy_image(self.dataset_dir / v_img, 150, 150, color=(40, i * 10, 50))
            vl_sha = _make_dummy_label(self.dataset_dir / v_lbl, ["1 0.5 0.5 0.2 0.2"])
            rows.append({
                "id": f"v{i}",
                "split": "val",
                "image": v_img,
                "label": v_lbl,
                "sha256": v_sha,
                "label_sha256": vl_sha,
                "width": 150,
                "height": 150,
            })

        # Test row omitted from disk
        rows.append({
            "id": "test_missing",
            "split": "test",
            "image": "images/test/missing.png",
            "label": "labels/test/missing.txt",
            "sha256": "a" * 64,
            "label_sha256": "b" * 64,
            "width": 150,
            "height": 150,
        })

        # select_head_presence_crops must succeed without error
        crops = select_head_presence_crops(rows, self.dataset_dir, train_per_class=4, val_per_class=4, seed=42)
        self.assertNotIn("test", crops)

    def test_existing_output_refused(self) -> None:
        runs_dir = Path(__file__).resolve().parents[1] / "runs"
        existing_sub = runs_dir / "_test_presence_existing_dir"
        existing_sub.mkdir(parents=True, exist_ok=True)
        try:
            with self.assertRaises(SystemExit) as ctx:
                main([
                    "--dataset", str(Path(__file__).resolve().parents[1] / "datasets"),
                    "--expected-manifest-sha256", "0" * 64,
                    "--output", str(existing_sub),
                ])
            self.assertNotEqual(ctx.exception.code, 0)
        finally:
            if existing_sub.exists():
                existing_sub.rmdir()

    def test_threshold_selection_oracle_and_orientation(self) -> None:
        # Well-separated predictions:
        # Class 0 (head): higher probs
        # Class 1 (background): lower probs
        probs = [0.85, 0.90, 0.95, 0.99, 0.05, 0.10, 0.12, 0.15]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]

        result = select_head_presence_threshold(probs, labels)
        self.assertTrue(result["eligible"])
        self.assertTrue(result["feasible"])
        self.assertGreaterEqual(result["headRecall"], 0.98)
        self.assertGreaterEqual(result["backgroundRejection"], 0.93)
        self.assertGreaterEqual(result["min4"], 0.93)
        self.assertEqual(result["confusion"]["falseHeads"], 0)
        self.assertEqual(result["confusion"]["missedHeads"], 0)

    def test_threshold_infeasible_gate(self) -> None:
        # Inseparable predictions
        probs = [0.50, 0.50, 0.50, 0.50, 0.50, 0.50]
        labels = [0, 0, 0, 1, 1, 1]

        result = select_head_presence_threshold(probs, labels)
        # Cannot separate with headRecall >= 0.98 and min4 >= 0.93
        self.assertFalse(result["eligible"])
        self.assertFalse(result["feasible"])
        self.assertIsNotNone(result["threshold"])

    def test_boundary_equal_near_confidence_handled(self) -> None:
        # Test values near 0.5 and math.nextafter
        p0 = 0.5
        p_up = math.nextafter(0.5, 1.0)
        p_dn = math.nextafter(0.5, 0.0)
        probs = [0.01, p_dn, p0, p_up, 0.99]
        labels = [1, 1, 0, 0, 0]

        result = select_head_presence_threshold(probs, labels)
        self.assertTrue(math.isfinite(result["threshold"]))
        self.assertTrue(0.0 < result["threshold"] < 1.0)

    def test_finite_json_profile_compatibility(self) -> None:
        probs = [0.85, 0.90, 0.95, 0.99, 0.05, 0.10, 0.12, 0.15]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        val_res = select_head_presence_threshold(probs, labels)

        dummy_profile = {
            "protocol": "head-presence-logistic-clip-v1",
            "scope": "Train/Val candidate only; not independent Test",
            "encoderSha256": "a" * 64,
            "manifestSha256": "b" * 64,
            "cropManifestSha256": "c" * 64,
            "coefficients": [0.01] * 512,
            "bias": 0.5,
            "threshold": val_res["threshold"],
            "eligible": val_res["eligible"],
            "candidateVal": val_res,
        }

        # Must serialize cleanly without allow_nan
        json_str = json.dumps(dummy_profile, allow_nan=False)
        loaded = json.loads(json_str)
        self.assertEqual(loaded["protocol"], "head-presence-logistic-clip-v1")
        self.assertEqual(len(loaded["coefficients"]), 512)
        self.assertTrue(loaded["eligible"])


if __name__ == "__main__":
    unittest.main()
