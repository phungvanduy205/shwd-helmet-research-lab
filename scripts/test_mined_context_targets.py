#!/usr/bin/env python3
"""Unit tests for mined context targets loader and integration."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts.mined_context_targets import load_mined_targets
from scripts.prepare_train_context_crops import build_context_crops
from scripts.test_prepare_train_context_crops import create_synthetic_dataset


class TestMinedContextTargets(unittest.TestCase):
    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp(prefix="test_mined_targets_")
        self.addCleanup(lambda: shutil.rmtree(self.test_dir, ignore_errors=True))
        self.root = Path(self.test_dir)

        # 3 train images, 1 val, 1 test. All 300x300.
        # Image 0 has a small head: 0.025 * 300 = 7.5 px -> 24 px at 960 full-frame (<= 32 px)
        train_labels = [
            "0 0.5 0.5 0.025 0.025\n1 0.2 0.2 0.025 0.025\n",
            "0 0.5 0.5 0.025 0.025\n",
            "1 0.5 0.5 0.025 0.025\n",
        ]
        self.dataset_dir, self.manifest_sha, self.split_counts = create_synthetic_dataset(
            self.root,
            split_counts={"train": 3, "val": 1, "test": 1},
            train_labels=train_labels,
        )

        manifest_rows = json.loads((self.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
        self.rows = manifest_rows
        self.train_rows = [r for r in manifest_rows if r["split"] == "train"]
        self.val_rows = [r for r in manifest_rows if r["split"] == "val"]
        self.t0 = self.train_rows[0]

        self.valid_weights_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

    def _make_mining_dir(
        self,
        name: str = "mining_valid",
        *,
        manifest_sha: str | None = None,
        weights_sha_before: str | None = None,
        weights_sha_after: str | None = None,
        dataset_path: str | None = None,
        status: str = "completed",
        is_train_mining: bool = True,
        model: str = "yolov8",
        limit: Any = None,
        processed_images: int = 3,
        total_train_images: int = 3,
        error_rows: list[dict] | None = None,
    ) -> Path:
        mining_path = self.root / name
        mining_path.mkdir(parents=True, exist_ok=True)

        m_sha = self.manifest_sha if manifest_sha is None else manifest_sha
        w_before = self.valid_weights_sha if weights_sha_before is None else weights_sha_before
        w_after = self.valid_weights_sha if weights_sha_after is None else weights_sha_after
        ds_path = str(self.dataset_dir.resolve()) if dataset_path is None else dataset_path

        summary = {
            "status": status,
            "is_train_mining": is_train_mining,
            "model": model,
            "dataset_manifest_sha256_before": m_sha.lower(),
            "dataset_manifest_sha256_after": m_sha.lower(),
            "weights_sha256_before": w_before.lower(),
            "weights_sha256_after": w_after.lower(),
            "processed_images": processed_images,
            "total_train_images": total_train_images,
            "limit": limit,
            "dataset": ds_path,
        }
        (mining_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if error_rows is None:
            error_rows = [
                {
                    "error_id": f"{self.t0['id']}:1:missed_head",
                    "reason": "missed_head",
                    "image_id": self.t0["id"],
                    "image_rel": self.t0["image"],
                    "line_number": 1,
                    "image_sha256": self.t0["sha256"],
                    "label_sha256": self.t0["label_sha256"],
                    "gt_class_id": 0,
                }
            ]

        lines = [json.dumps(r) for r in error_rows]
        (mining_path / "errors.jsonl").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        return mining_path

    def test_valid_full_provenance(self) -> None:
        mining_dir = self._make_mining_dir()
        targets, meta = load_mined_targets(
            mining_dir, self.dataset_dir, self.manifest_sha, self.rows
        )
        self.assertIn(self.t0["id"], targets)
        self.assertEqual(len(targets[self.t0["id"]]), 1)
        err = targets[self.t0["id"]][0]
        self.assertEqual(err["error_id"], f"{self.t0['id']}:1:missed_head")
        self.assertEqual(meta["sourceManifestSha256"], self.manifest_sha.lower())
        self.assertEqual(meta["targetPolicy"], "mined_small_heads_missed_or_wrong_class")
        self.assertEqual(meta["checkpointSha256"], self.valid_weights_sha)

    def test_stale_manifest_mismatch_refused(self) -> None:
        bad_sha = "0000000000000000000000000000000000000000000000000000000000000000"
        mining_dir = self._make_mining_dir("mining_stale_manifest", manifest_sha=bad_sha)
        with self.assertRaises(ValueError) as ctx:
            load_mined_targets(mining_dir, self.dataset_dir, self.manifest_sha, self.rows)
        self.assertIn("Mining manifest SHA mismatch", str(ctx.exception))

    def test_checkpoint_mismatch_refused(self) -> None:
        w_diff = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
        mining_dir = self._make_mining_dir(
            "mining_diff_checkpoint", weights_sha_after=w_diff
        )
        with self.assertRaises(ValueError) as ctx:
            load_mined_targets(mining_dir, self.dataset_dir, self.manifest_sha, self.rows)
        self.assertIn("Mining checkpoint weights SHA mismatch", str(ctx.exception))

    def test_wrong_image_or_label_hash_refused(self) -> None:
        bad_hash = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
        err_bad_img = [
            {
                "error_id": "err_1",
                "reason": "missed_head",
                "image_id": self.t0["id"],
                "image_rel": self.t0["image"],
                "line_number": 1,
                "image_sha256": bad_hash,
                "label_sha256": self.t0["label_sha256"],
                "gt_class_id": 0,
            }
        ]
        mining_dir_img = self._make_mining_dir("mining_bad_img_hash", error_rows=err_bad_img)
        with self.assertRaises(ValueError) as ctx:
            load_mined_targets(mining_dir_img, self.dataset_dir, self.manifest_sha, self.rows)
        self.assertIn("image_sha256 mismatch", str(ctx.exception))

        err_bad_lbl = [
            {
                "error_id": "err_2",
                "reason": "missed_head",
                "image_id": self.t0["id"],
                "image_rel": self.t0["image"],
                "line_number": 1,
                "image_sha256": self.t0["sha256"],
                "label_sha256": bad_hash,
                "gt_class_id": 0,
            }
        ]
        mining_dir_lbl = self._make_mining_dir("mining_bad_lbl_hash", error_rows=err_bad_lbl)
        with self.assertRaises(ValueError) as ctx:
            load_mined_targets(mining_dir_lbl, self.dataset_dir, self.manifest_sha, self.rows)
        self.assertIn("label_sha256 mismatch", str(ctx.exception))

    def test_wrong_class_or_line_refused(self) -> None:
        # Line 1 is class 0, declared as 1 -> class mismatch
        err_bad_cls = [
            {
                "error_id": "err_bad_cls",
                "reason": "missed_head",
                "image_id": self.t0["id"],
                "image_rel": self.t0["image"],
                "line_number": 1,
                "image_sha256": self.t0["sha256"],
                "label_sha256": self.t0["label_sha256"],
                "gt_class_id": 1,
            }
        ]
        mining_dir_cls = self._make_mining_dir("mining_bad_cls", error_rows=err_bad_cls)
        with self.assertRaises(ValueError) as ctx:
            load_mined_targets(mining_dir_cls, self.dataset_dir, self.manifest_sha, self.rows)
        self.assertIn("Class mismatch", str(ctx.exception))

        # Line 99 does not exist
        err_bad_line = [
            {
                "error_id": "err_bad_line",
                "reason": "missed_head",
                "image_id": self.t0["id"],
                "image_rel": self.t0["image"],
                "line_number": 99,
                "image_sha256": self.t0["sha256"],
                "label_sha256": self.t0["label_sha256"],
                "gt_class_id": 0,
            }
        ]
        mining_dir_line = self._make_mining_dir("mining_bad_line", error_rows=err_bad_line)
        with self.assertRaises(ValueError) as ctx:
            load_mined_targets(mining_dir_line, self.dataset_dir, self.manifest_sha, self.rows)
        self.assertIn("Line number 99 not found", str(ctx.exception))

        # bool line number rejected
        err_bool_line = [
            {
                "error_id": "err_bool_line",
                "reason": "missed_head",
                "image_id": self.t0["id"],
                "image_rel": self.t0["image"],
                "line_number": True,
                "image_sha256": self.t0["sha256"],
                "label_sha256": self.t0["label_sha256"],
                "gt_class_id": 0,
            }
        ]
        mining_dir_bool = self._make_mining_dir("mining_bool_line", error_rows=err_bool_line)
        with self.assertRaises(ValueError) as ctx:
            load_mined_targets(mining_dir_bool, self.dataset_dir, self.manifest_sha, self.rows)
        self.assertIn("line_number", str(ctx.exception))

    def test_heldout_reference_refused(self) -> None:
        v0 = self.val_rows[0]
        err_heldout = [
            {
                "error_id": "err_heldout",
                "reason": "missed_head",
                "image_id": v0["id"],
                "image_rel": v0["image"],
                "line_number": 1,
                "image_sha256": v0["sha256"],
                "label_sha256": v0["label_sha256"],
                "gt_class_id": 0,
            }
        ]
        mining_dir_heldout = self._make_mining_dir("mining_heldout", error_rows=err_heldout)
        with self.assertRaises(ValueError) as ctx:
            load_mined_targets(mining_dir_heldout, self.dataset_dir, self.manifest_sha, self.rows)
        self.assertIn("references heldout image", str(ctx.exception))

    def test_duplicate_error_id_or_target_refused(self) -> None:
        err_dup_id = [
            {
                "error_id": "same_id",
                "reason": "missed_head",
                "image_id": self.t0["id"],
                "image_rel": self.t0["image"],
                "line_number": 1,
                "image_sha256": self.t0["sha256"],
                "label_sha256": self.t0["label_sha256"],
                "gt_class_id": 0,
            },
            {
                "error_id": "same_id",
                "reason": "missed_head",
                "image_id": self.t0["id"],
                "image_rel": self.t0["image"],
                "line_number": 2,
                "image_sha256": self.t0["sha256"],
                "label_sha256": self.t0["label_sha256"],
                "gt_class_id": 1,
            },
        ]
        mining_dup_id = self._make_mining_dir("mining_dup_id", error_rows=err_dup_id)
        with self.assertRaises(ValueError) as ctx:
            load_mined_targets(mining_dup_id, self.dataset_dir, self.manifest_sha, self.rows)
        self.assertIn("Duplicate error_id", str(ctx.exception))

        err_dup_target = [
            {
                "error_id": "id_1",
                "reason": "missed_head",
                "image_id": self.t0["id"],
                "image_rel": self.t0["image"],
                "line_number": 1,
                "image_sha256": self.t0["sha256"],
                "label_sha256": self.t0["label_sha256"],
                "gt_class_id": 0,
            },
            {
                "error_id": "id_2",
                "reason": "wrong_class",
                "image_id": self.t0["id"],
                "image_rel": self.t0["image"],
                "line_number": 1,
                "image_sha256": self.t0["sha256"],
                "label_sha256": self.t0["label_sha256"],
                "gt_class_id": 0,
            },
        ]
        mining_dup_target = self._make_mining_dir("mining_dup_target", error_rows=err_dup_target)
        with self.assertRaises(ValueError) as ctx:
            load_mined_targets(mining_dup_target, self.dataset_dir, self.manifest_sha, self.rows)
        self.assertIn("Duplicate error for image", str(ctx.exception))

    def test_empty_errors_nofallback(self) -> None:
        mining_empty = self._make_mining_dir("mining_empty", error_rows=[])
        targets, meta = load_mined_targets(
            mining_empty, self.dataset_dir, self.manifest_sha, self.rows
        )
        self.assertEqual(targets, {})
        self.assertIn("miningSummarySha256", meta)

    def test_integrated_builder_mining_mode(self) -> None:
        mining_dir = self._make_mining_dir("mining_integrated")
        out_dir = self.root / "output_crops_mining"

        summary = build_context_crops(
            dataset_dir=self.dataset_dir,
            output_dir=out_dir,
            limit=10,
            mining_dir=mining_dir,
            expected_manifest_sha256=self.manifest_sha,
            expected_counts=self.split_counts,
        )

        self.assertIn("mining", summary)
        self.assertEqual(summary["mining"]["miningModel"], "yolov8")

        # Verify crop manifest records
        crop_manifest = json.loads((out_dir / "crop-manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(len(crop_manifest) > 0)

        for rec in crop_manifest:
            # All derived crops must come from the target parent t0
            self.assertEqual(rec["source_id"], self.t0["id"])
            self.assertIn(f"{self.t0['id']}:1:missed_head", rec["sourceMiningErrorIds"])
            self.assertEqual(rec["semanticReviewStatus"], "pending")
            self.assertEqual(rec["labelsProvenance"], "inherited")
            self.assertEqual(rec["targetPolicy"], "mined_small_heads_missed_or_wrong_class")

    def test_repeat_deterministic_dry_run_no_writes(self) -> None:
        mining_dir = self._make_mining_dir("mining_dryrun")
        out_dir = self.root / "output_dryrun"

        summary1 = build_context_crops(
            dataset_dir=self.dataset_dir,
            output_dir=out_dir,
            limit=10,
            dry_run=True,
            mining_dir=mining_dir,
            expected_manifest_sha256=self.manifest_sha,
            expected_counts=self.split_counts,
        )
        summary2 = build_context_crops(
            dataset_dir=self.dataset_dir,
            output_dir=out_dir,
            limit=10,
            dry_run=True,
            mining_dir=mining_dir,
            expected_manifest_sha256=self.manifest_sha,
            expected_counts=self.split_counts,
        )

        self.assertEqual(summary1, summary2)
        self.assertFalse(out_dir.exists())


if __name__ == "__main__":
    unittest.main()
