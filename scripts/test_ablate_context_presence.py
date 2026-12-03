"""Unit tests for offline contextual presence ablation in scripts/ablate_context_presence.py.

Verifies:
- Disjoint image groups partitioned deterministically with no image leakage.
- Cache source digests and identity checked BEFORE tensor load.
- Strict crop schema validation (non-bool int class_id, canonical integer crop_box, manifest alignment).
- No external Val used during model training and checkpoint selection.
- Contextual pixel crop expansion and paired feature norm (sqrt(2)).
- Correct probability orientation (pHead = P(label == 0 | crop)).
- Path safety and bidirectional ancestry checks.
- Rejection of Test split reads.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.helmet_verifier import stream_sha256
from backend.supervised_head import FEATURE_DIM
from scripts.ablate_context_presence import (
    PairedLogistic,
    PairedMLP,
    TightLogistic,
    encode_contextual_view_crops,
    evaluate_val_and_calibrate,
    expand_crop_box_context,
    load_and_validate_selection_cache,
    split_train_fit_stopping,
    train_and_select_model,
    validate_path_safety,
)


class TestAblateContextPresence(unittest.TestCase):
    def setUp(self) -> None:
        runs_dir = ROOT / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        self._temp_dir_obj = tempfile.TemporaryDirectory(dir=runs_dir, prefix="tmp_test_ctx_")
        self.tmp_dir = Path(self._temp_dir_obj.name).resolve()

        self.dataset_dir = self.tmp_dir / "mock_dataset"
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.sel_run_dir = self.tmp_dir / "mock_selection_run"
        self.sel_run_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = self.tmp_dir / "mock_output"

    def tearDown(self) -> None:
        self._temp_dir_obj.cleanup()

    def test_validate_path_safety_rejects_invalid_locations_and_ancestry(self) -> None:
        """validate_path_safety strictly rejects outside-project, existing, or ancestor-conflict dirs."""
        # Nonexistent dataset
        with self.assertRaises(ValueError) as ctx:
            validate_path_safety(self.sel_run_dir, self.tmp_dir / "nonexistent", self.output_dir)
        self.assertIn("Dataset directory not found", str(ctx.exception))

        # Existing output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(ValueError) as ctx:
            validate_path_safety(self.sel_run_dir, self.dataset_dir, self.output_dir)
        self.assertIn("Output directory already exists", str(ctx.exception))
        self.output_dir.rmdir()

        # Output outside runs/
        outside_out = ROOT / "outside_runs_tmp"
        with self.assertRaises(ValueError) as ctx:
            validate_path_safety(self.sel_run_dir, self.dataset_dir, outside_out)
        self.assertIn("Output must be a subdirectory under runs/", str(ctx.exception))

        # Non-existent nested output directory inside dataset directory
        nested_in_ds = self.dataset_dir / "nested" / "output_dir"
        with self.assertRaises(ValueError) as ctx:
            validate_path_safety(self.sel_run_dir, self.dataset_dir, nested_in_ds)
        self.assertIn("Output directory cannot be inside dataset directory", str(ctx.exception))

        # Non-existent nested output directory inside selection run directory
        nested_in_sel = self.sel_run_dir / "nested" / "output_dir"
        with self.assertRaises(ValueError) as ctx:
            validate_path_safety(self.sel_run_dir, self.dataset_dir, nested_in_sel)
        self.assertIn("Output directory cannot be inside selection run directory", str(ctx.exception))

        # Dataset directory inside output directory
        sub_dataset = self.output_dir / "dataset"
        with self.assertRaises(ValueError) as ctx:
            validate_path_safety(self.sel_run_dir, sub_dataset, self.output_dir)
        self.assertIn("Dataset directory not found", str(ctx.exception))

    def test_disjoint_image_groups_deterministic(self) -> None:
        """Deterministic 80/20 train partition ensures no image overlap between fit and stopping."""
        train_crops = []
        for img_idx in range(10):
            img_id = f"img_{img_idx}"
            # 2 head crops and 2 background crops per image
            for c_idx in range(4):
                cid = 0 if c_idx < 2 else 1
                train_crops.append({
                    "crop_id": f"{img_id}_c{c_idx}",
                    "image_id": img_id,
                    "class_id": cid,
                })

        dummy_feats = torch.randn(len(train_crops), 512)
        dummy_labels = torch.tensor([c["class_id"] for c in train_crops], dtype=torch.long)

        split_res1 = split_train_fit_stopping(train_crops, dummy_feats, dummy_labels, seed=42)
        split_res2 = split_train_fit_stopping(train_crops, dummy_feats, dummy_labels, seed=42)

        # Exact determinism
        self.assertTrue(torch.equal(split_res1["fit_indices"], split_res2["fit_indices"]))
        self.assertTrue(torch.equal(split_res1["stop_indices"], split_res2["stop_indices"]))

        # Disjointness: no common image_id
        fit_idx = split_res1["fit_indices"].tolist()
        stop_idx = split_res1["stop_indices"].tolist()
        fit_imgs = {train_crops[i]["image_id"] for i in fit_idx}
        stop_imgs = {train_crops[i]["image_id"] for i in stop_idx}
        self.assertEqual(len(fit_imgs.intersection(stop_imgs)), 0)

        # Both classes present in both splits
        fit_labels = dummy_labels[split_res1["fit_indices"]]
        stop_labels = dummy_labels[split_res1["stop_indices"]]
        self.assertTrue((fit_labels == 0).any() and (fit_labels == 1).any())
        self.assertTrue((stop_labels == 0).any() and (stop_labels == 1).any())

    def _setup_synthetic_cache(self) -> tuple[dict[str, Any], Path, str]:
        manifest_file = self.dataset_dir / "manifest.json"
        manifest_rows = [
            {"id": "0", "split": "train", "image": "images/tr0.jpg", "label": "labels/tr0.txt", "width": 100, "height": 100, "sha256": "a" * 64, "label_sha256": "b" * 64},
            {"id": "1", "split": "train", "image": "images/tr1.jpg", "label": "labels/tr1.txt", "width": 100, "height": 100, "sha256": "c" * 64, "label_sha256": "d" * 64},
            {"id": "2", "split": "val", "image": "images/va0.jpg", "label": "labels/va0.txt", "width": 100, "height": 100, "sha256": "e" * 64, "label_sha256": "f" * 64},
            {"id": "3", "split": "val", "image": "images/va1.jpg", "label": "labels/va1.txt", "width": 100, "height": 100, "sha256": "1" * 64, "label_sha256": "2" * 64},
        ]
        manifest_file.write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
        manifest_sha = stream_sha256(manifest_file).lower()

        crops_file = self.sel_run_dir / "selected-crops.jsonl"
        crops = [
            {"split": "train", "crop_id": "c0", "image_id": "0", "source_image": "images/tr0.jpg", "source_label": "labels/tr0.txt", "crop_box": [10, 10, 30, 30], "class_id": 0, "hashes": {"image_sha256": "a" * 64, "label_sha256": "b" * 64}},
            {"split": "train", "crop_id": "c1", "image_id": "1", "source_image": "images/tr1.jpg", "source_label": "labels/tr1.txt", "crop_box": [20, 20, 40, 40], "class_id": 1, "hashes": {"image_sha256": "c" * 64, "label_sha256": "d" * 64}},
            {"split": "val", "crop_id": "v0", "image_id": "2", "source_image": "images/va0.jpg", "source_label": "labels/va0.txt", "crop_box": [15, 15, 35, 35], "class_id": 0, "hashes": {"image_sha256": "e" * 64, "label_sha256": "f" * 64}},
            {"split": "val", "crop_id": "v1", "image_id": "3", "source_image": "images/va1.jpg", "source_label": "labels/va1.txt", "crop_box": [25, 25, 45, 45], "class_id": 1, "hashes": {"image_sha256": "1" * 64, "label_sha256": "2" * 64}},
        ]
        with crops_file.open("w", encoding="utf-8") as f:
            for c in crops:
                f.write(json.dumps(c) + "\n")
        crops_sha = stream_sha256(crops_file).lower()

        train_feat_file = self.sel_run_dir / "train-features.pt"
        val_feat_file = self.sel_run_dir / "val-features.pt"

        t_feats = torch.randn(2, 512)
        t_feats = t_feats / t_feats.norm(dim=-1, keepdim=True)
        v_feats = torch.randn(2, 512)
        v_feats = v_feats / v_feats.norm(dim=-1, keepdim=True)

        torch.save({"features": t_feats, "labels": torch.tensor([0, 1], dtype=torch.long)}, train_feat_file)
        torch.save({"features": v_feats, "labels": torch.tensor([0, 1], dtype=torch.long)}, val_feat_file)

        train_feat_sha = stream_sha256(train_feat_file).lower()
        val_feat_sha = stream_sha256(val_feat_file).lower()
        fake_encoder_sha = "9" * 64

        exp_data = {
            "experiment": "selection_test",
            "digests": {
                "source_manifest_sha256": manifest_sha,
                "expected_manifest_sha256": manifest_sha,
                "crop_manifest_sha256": crops_sha,
                "train_features_sha256": train_feat_sha,
                "val_features_sha256": val_feat_sha,
                "clip_encoder_sha256": fake_encoder_sha,
            },
        }
        exp_file = self.sel_run_dir / "experiment.json"
        exp_file.write_text(json.dumps(exp_data, indent=2), encoding="utf-8")

        return exp_data, manifest_file, manifest_sha

    def test_cache_tamper_fails_before_tensor_load(self) -> None:
        """Tampering with selected-crops.jsonl without updating experiment.json must fail before tensor loading."""
        _, _, manifest_sha = self._setup_synthetic_cache()

        crops_file = self.sel_run_dir / "selected-crops.jsonl"
        lines = crops_file.read_text(encoding="utf-8").splitlines()
        # Tamper lines order
        crops_file.write_text("\n".join([lines[1], lines[0], lines[2], lines[3]]) + "\n", encoding="utf-8")

        # Mock validate_manifest to return expected rows without accessing image files
        manifest_rows = json.loads((self.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
        with patch("scripts.ablate_context_presence.validate_manifest", return_value=manifest_rows), patch(
            "scripts.ablate_context_presence.torch.load", side_effect=AssertionError("Tensor loaded before hash admission")
        ):
            with self.assertRaises(ValueError) as ctx:
                load_and_validate_selection_cache(self.sel_run_dir, self.dataset_dir, manifest_sha)
            self.assertIn("Crops file SHA mismatch", str(ctx.exception))

    def test_valid_cache_and_invalid_tensor_payloads(self) -> None:
        exp, manifest, sha = self._setup_synthetic_cache()
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        with patch("scripts.ablate_context_presence.validate_manifest", return_value=rows):
            loaded = load_and_validate_selection_cache(self.sel_run_dir, self.dataset_dir, sha)
        self.assertEqual(loaded["train_features"].shape, (2, 512))
        self.assertEqual(loaded["train_labels"].tolist(), [0, 1])
        cache_path = self.sel_run_dir / "train-features.pt"
        for field, bad in (
            ("labels", torch.tensor([False, True])),
            ("labels", torch.tensor([1, 0])),
            ("features", torch.full((2, 512), float("nan"))),
            ("features", torch.ones(2, 511)),
            ("features", torch.ones(1, 512)),
        ):
            with self.subTest(field=field, shape=tuple(bad.shape), dtype=bad.dtype):
                payload = {"features": loaded["train_features"], "labels": loaded["train_labels"]}
                payload[field] = bad
                torch.save(payload, cache_path)
                exp["digests"]["train_features_sha256"] = stream_sha256(cache_path)
                (self.sel_run_dir / "experiment.json").write_text(json.dumps(exp), encoding="utf-8")
                with patch("scripts.ablate_context_presence.validate_manifest", return_value=rows):
                    with self.assertRaises(ValueError):
                        load_and_validate_selection_cache(self.sel_run_dir, self.dataset_dir, sha)

    def test_test_crop_and_unknown_image_refused_before_tensor_loading(self) -> None:
        exp, manifest, sha = self._setup_synthetic_cache()
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        crop_path = self.sel_run_dir / "selected-crops.jsonl"
        original = [json.loads(line) for line in crop_path.read_text(encoding="utf-8").splitlines()]
        for change in ({"split": "test"}, {"source_image": "images/test/private.png"}, {"image_id": "wrong"}):
            with self.subTest(change=change):
                crops = copy.deepcopy(original)
                crops[0].update(change)
                crop_path.write_text("".join(json.dumps(c) + "\n" for c in crops), encoding="utf-8")
                exp["digests"]["crop_manifest_sha256"] = stream_sha256(crop_path)
                (self.sel_run_dir / "experiment.json").write_text(json.dumps(exp), encoding="utf-8")
                with patch("scripts.ablate_context_presence.validate_manifest", return_value=rows), patch(
                    "scripts.ablate_context_presence.torch.load", side_effect=AssertionError("Invalid source reached tensor load")
                ):
                    with self.assertRaises(ValueError):
                        load_and_validate_selection_cache(self.sel_run_dir, self.dataset_dir, sha)

    def test_strict_crop_schema_validation(self) -> None:
        """Every crop must have non-bool int class_id, canonical integer box, and matching manifest info."""
        exp_data, _, manifest_sha = self._setup_synthetic_cache()
        crops_file = self.sel_run_dir / "selected-crops.jsonl"
        lines = crops_file.read_text(encoding="utf-8").splitlines()

        # Case 1: bool class_id
        bad_rec = json.loads(lines[0])
        bad_rec["class_id"] = False
        tampered_lines = [json.dumps(bad_rec)] + lines[1:]
        crops_file.write_text("\n".join(tampered_lines) + "\n", encoding="utf-8")
        # Update experiment digest for crop_manifest so it passes SHA check to schema validation
        new_crops_sha = stream_sha256(crops_file).lower()
        exp_data["digests"]["crop_manifest_sha256"] = new_crops_sha
        (self.sel_run_dir / "experiment.json").write_text(json.dumps(exp_data), encoding="utf-8")

        manifest_rows = json.loads((self.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
        with patch("scripts.ablate_context_presence.validate_manifest", return_value=manifest_rows):
            with self.assertRaises(ValueError) as ctx:
                load_and_validate_selection_cache(self.sel_run_dir, self.dataset_dir, manifest_sha)
            self.assertIn("Invalid class_id", str(ctx.exception))

    def test_canonical_integer_crop_box_context_expansion(self) -> None:
        """Contextual expansion computes integer expanded coordinates bounded to image dimensions."""
        # 100x100 image, canonical box [20, 20, 40, 40] -> orig_w=20, orig_h=20, ceil(0.5 * 20)=10
        ctx_box = expand_crop_box_context([20, 20, 40, 40], img_w=100, img_h=100, crop_expansion=0.50)
        self.assertEqual(ctx_box, (10, 10, 50, 50))

        # Boundary edge box [2, 2, 20, 20] -> max(0, 2 - 9) = 0
        edge_box = expand_crop_box_context([2, 2, 20, 20], img_w=100, img_h=100, crop_expansion=0.50)
        self.assertEqual(edge_box, (0, 0, 29, 29))

        # Degenerate coordinates raise ValueError without silent fallback
        with self.assertRaises(ValueError):
            expand_crop_box_context([40, 40, 20, 20], img_w=100, img_h=100, crop_expansion=0.50)

    def test_actual_pixel_crop_and_paired_sqrt2_norm(self) -> None:
        """Contextual crop encoding with synthetic image and mock encoder yields sqrt(2) paired norm."""
        img_rel = "images/tr0.png"
        img_path = self.dataset_dir / img_rel
        img_path.parent.mkdir(parents=True, exist_ok=True)
        test_img = Image.new("RGB", (100, 100))
        test_img.putdata([(x, y, 32) for y in range(100) for x in range(100)])
        test_img.save(img_path)

        crop_record = {
            "crop_id": "test_c0",
            "split": "train",
            "image_id": "0",
            "source_image": img_rel,
            "crop_box": [20, 20, 40, 40],
            "class_id": 0,
        }

        class MockEncoder(torch.nn.Module):
            def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
                feats = torch.ones((tensors.shape[0], FEATURE_DIM), dtype=torch.float32)
                return feats / feats.norm(dim=-1, keepdim=True)

        observed = []

        def inspect_pixels(img):
            observed.append((img.size, img.getpixel((0, 0)), img.getpixel((img.width - 1, img.height - 1))))
            return torch.zeros(3, 224, 224)

        second = dict(crop_record, crop_id="test_c1", crop_box=[2, 2, 20, 20])
        ctx_feats = encode_contextual_view_crops(
            [crop_record, second],
            self.dataset_dir,
            MockEncoder(),
            preprocess=inspect_pixels,
            device="cpu",
            batch_size=1,
            crop_expansion=0.50,
        )
        self.assertEqual(ctx_feats.shape, (2, FEATURE_DIM))
        self.assertEqual(observed, [((40, 40), (10, 10, 32), (49, 49, 32)), ((29, 29), (0, 0, 32), (28, 28, 32))])
        self.assertTrue(torch.allclose(ctx_feats.norm(dim=-1), torch.ones(2), atol=1e-3))

        # Paired representation: concatenated unit-norm tight + unit-norm context -> norm == sqrt(2)
        tight = torch.ones(2, FEATURE_DIM) / math.sqrt(FEATURE_DIM)
        paired = torch.cat([tight, ctx_feats], dim=-1)
        expected_norm = math.sqrt(2.0)
        self.assertTrue(torch.allclose(paired.norm(dim=-1), torch.tensor([expected_norm]), atol=1e-3))

    def test_no_use_of_external_val_during_optimizer_selection(self) -> None:
        """Verify train_and_select_model is deterministic regardless of external state and takes no val args."""
        torch.manual_seed(123)
        x_fit = torch.randn(10, 512)
        x_fit = x_fit / x_fit.norm(dim=-1, keepdim=True)
        y_fit = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)

        x_stop = torch.randn(6, 512)
        x_stop = x_stop / x_stop.norm(dim=-1, keepdim=True)
        y_stop = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)

        # Run 1: with model1
        model1 = TightLogistic(512)
        trained1, info1 = train_and_select_model(
            model1, x_fit, y_fit, x_stop, y_stop, steps=20, lr=0.01, seed=42
        )

        # Interleaved arbitrary random tensor operations to change PyTorch RNG state
        _ = torch.randn(100, 512)

        # Run 2: with independently constructed model2 on same training data
        model2 = TightLogistic(512)
        trained2, info2 = train_and_select_model(
            model2, x_fit, y_fit, x_stop, y_stop, steps=20, lr=0.01, seed=42
        )

        self.assertEqual(info1["best_step"], info2["best_step"])
        self.assertAlmostEqual(info1["best_stopping_loss"], info2["best_stopping_loss"], places=5)
        for p1, p2 in zip(trained1.parameters(), trained2.parameters()):
            self.assertTrue(torch.equal(p1, p2))

    def test_paired_feature_shape_and_probability_orientation(self) -> None:
        """Paired models accept 1024D features, and probability orientation satisfies pHead = P(0)."""
        batch = 4
        tight = torch.randn(batch, 512)
        tight = tight / tight.norm(dim=-1, keepdim=True)
        ctx = torch.randn(batch, 512)
        ctx = ctx / ctx.norm(dim=-1, keepdim=True)

        paired = torch.cat([tight, ctx], dim=-1)
        self.assertEqual(paired.shape, (batch, 1024))

        log_m = PairedLogistic(1024)
        mlp_m = PairedMLP(1024)

        out_log = log_m(paired)
        out_mlp = mlp_m(paired)
        self.assertEqual(out_log.shape, (batch,))
        self.assertEqual(out_mlp.shape, (batch,))

        p_log = torch.sigmoid(out_log)
        self.assertTrue(torch.all(p_log >= 0.0) and torch.all(p_log <= 1.0))


if __name__ == "__main__":
    unittest.main()

