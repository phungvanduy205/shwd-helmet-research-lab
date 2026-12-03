"""Standard-library unit tests for training dataset revision lineage and validation.

Validates pure lineage verification, train-only class correction, bbox drift detection,
holdout split freezing, provenance matching, and runner argument integration without torch/GPU.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.training_dataset_revision import validate_training_dataset, sha256_file


def _sha(text_or_bytes: str | bytes) -> str:
    data = text_or_bytes.encode("utf-8") if isinstance(text_or_bytes, str) else text_or_bytes
    return hashlib.sha256(data).hexdigest()


PATCH_SHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def _setup_synthetic_datasets(base_parent: Path) -> tuple[Path, Path]:
    datasets_root = base_parent / "datasets"
    datasets_root.mkdir(parents=True, exist_ok=True)

    baseline_dir = datasets_root / "shwd_reviewed_v11"
    candidate_dir = datasets_root / "shwd_reviewed_v12_candidate"
    for d in (baseline_dir, candidate_dir):
        (d / "images/train").mkdir(parents=True, exist_ok=True)
        (d / "images/val").mkdir(parents=True, exist_ok=True)
        (d / "images/test").mkdir(parents=True, exist_ok=True)
        (d / "labels/train").mkdir(parents=True, exist_ok=True)
        (d / "labels/val").mkdir(parents=True, exist_ok=True)
        (d / "labels/test").mkdir(parents=True, exist_ok=True)

    # 2 train images, 1 val, 1 test
    records = [
        {"id": "t1", "split": "train", "group": "g1", "lines": ["0 0.100000 0.200000 0.300000 0.400000\n", "1 0.500000 0.500000 0.100000 0.100000\n"]},
        {"id": "t2", "split": "train", "group": "g2", "lines": ["1 0.600000 0.600000 0.200000 0.200000\n"]},
        {"id": "v1", "split": "val", "group": "g3", "lines": ["0 0.700000 0.700000 0.200000 0.200000\n"]},
        {"id": "s1", "split": "test", "group": "g4", "lines": ["1 0.800000 0.800000 0.200000 0.200000\n"]},
    ]

    base_rows = []
    cand_rows = []

    for r in records:
        rid, split, group = r["id"], r["split"], r["group"]
        img_rel = f"images/{split}/{rid}.jpg"
        lbl_rel = f"labels/{split}/{rid}.txt"

        img_bytes = f"img-{rid}".encode("utf-8")
        img_sha = _sha(img_bytes)

        # Baseline files
        (baseline_dir / img_rel).write_bytes(img_bytes)
        base_lbl_bytes = "".join(r["lines"]).encode("utf-8")
        (baseline_dir / lbl_rel).write_bytes(base_lbl_bytes)
        base_lbl_sha = _sha(base_lbl_bytes)

        # Candidate files: image is identical
        (candidate_dir / img_rel).write_bytes(img_bytes)

        # Candidate label: t1 has line 1 corrected from 0 to 1
        if rid == "t1":
            cand_lbl_bytes = b"1 0.100000 0.200000 0.300000 0.400000\n1 0.500000 0.500000 0.100000 0.100000\n"
            cand_counts = {"0": 0, "1": 2}
        else:
            cand_lbl_bytes = base_lbl_bytes
            cand_counts = {"0": sum(1 for line in r["lines"] if line.startswith("0")),
                           "1": sum(1 for line in r["lines"] if line.startswith("1"))}

        (candidate_dir / lbl_rel).write_bytes(cand_lbl_bytes)
        cand_lbl_sha = _sha(cand_lbl_bytes)

        base_counts = {"0": sum(1 for line in r["lines"] if line.startswith("0")),
                       "1": sum(1 for line in r["lines"] if line.startswith("1"))}

        base_rows.append({
            "id": rid, "split": split, "group": group,
            "image": img_rel, "sha256": img_sha,
            "label": lbl_rel, "label_sha256": base_lbl_sha,
            "class_counts": base_counts,
        })
        cand_rows.append({
            "id": rid, "split": split, "group": group,
            "image": img_rel, "sha256": img_sha,
            "label": lbl_rel, "label_sha256": cand_lbl_sha,
            "class_counts": cand_counts,
        })

    (baseline_dir / "manifest.json").write_bytes(json.dumps(base_rows, indent=2).encode("utf-8"))
    base_manifest_sha = sha256_file(baseline_dir / "manifest.json")

    (candidate_dir / "manifest.json").write_bytes(json.dumps(cand_rows, indent=2).encode("utf-8"))

    # Candidate review-changes.json
    t1_base_lbl_sha = [r for r in base_rows if r["id"] == "t1"][0]["label_sha256"]
    t1_img_sha = [r for r in base_rows if r["id"] == "t1"][0]["sha256"]

    changes_payload = {
        "version": 1,
        "sourceManifestSha256": base_manifest_sha,
        "reviewPatchSha256": PATCH_SHA,
        "reviewAuthority": "ai-coordinator",
        "reviewState": "candidate",
        "totalChanges": 1,
        "changes": [
            {
                "imageId": "t1",
                "lineNumber": 1,
                "expectedOldClass": 0,
                "newClass": 1,
                "sourceImageSha256": t1_img_sha,
                "sourceLabelSha256": t1_base_lbl_sha,
                "reason": "Clear hat miss corrected to person head",
                "reviewEvidence": "High resolution inspection confirms head without hat",
            }
        ],
    }
    (candidate_dir / "review-changes.json").write_bytes(json.dumps(changes_payload, indent=2).encode("utf-8"))

    # Candidate revision-summary.json
    summary_payload = {
        "candidate": True,
        "source_untouched": True,
        "source_manifest_sha256": base_manifest_sha,
        "review_patch_sha256": PATCH_SHA,
        "changed_train_images_count": 1,
        "changed_boxes_count": 1,
        "class_transitions": {"0_to_1": 1, "1_to_0": 0},
        "image_counts": {"train": 2, "val": 1, "test": 1, "total": 4},
        "untouched_val_test_label_hashes": True,
    }
    (candidate_dir / "revision-summary.json").write_bytes(json.dumps(summary_payload, indent=2).encode("utf-8"))

    return baseline_dir, candidate_dir


class TestTrainingDatasetRevision(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._temp.name)
        self.baseline_dir, self.candidate_dir = _setup_synthetic_datasets(self.tmp_root)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_default_baseline_accepted(self) -> None:
        lineage = validate_training_dataset(self.baseline_dir, self.baseline_dir)
        self.assertTrue(lineage["isBaseline"])
        self.assertEqual(lineage["changedTrainImagesCount"], 0)
        self.assertEqual(lineage["changedBoxesCount"], 0)
        self.assertIsNone(lineage["reviewPatchSha256"])
        self.assertEqual(lineage["baselineManifestSha256"], lineage["candidateManifestSha256"])

    def test_accepted_train_class_correction(self) -> None:
        lineage = validate_training_dataset(self.candidate_dir, self.baseline_dir)
        self.assertFalse(lineage["isBaseline"])
        self.assertEqual(lineage["changedTrainImagesCount"], 1)
        self.assertEqual(lineage["changedBoxesCount"], 1)
        self.assertEqual(lineage["classTransitions"], {"0_to_1": 1, "1_to_0": 0})
        self.assertEqual(lineage["reviewPatchSha256"], PATCH_SHA)

    def test_rejected_changed_image_sha(self) -> None:
        cand_manifest_file = self.candidate_dir / "manifest.json"
        rows = json.loads(cand_manifest_file.read_bytes().decode("utf-8"))
        rows[0]["sha256"] = "0" * 64
        cand_manifest_file.write_bytes(json.dumps(rows).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "changed invariant attribute 'sha256'"):
            validate_training_dataset(self.candidate_dir, self.baseline_dir)

    def test_rejected_changed_split(self) -> None:
        cand_manifest_file = self.candidate_dir / "manifest.json"
        rows = json.loads(cand_manifest_file.read_bytes().decode("utf-8"))
        rows[0]["split"] = "val"
        cand_manifest_file.write_bytes(json.dumps(rows).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "changed invariant attribute 'split'"):
            validate_training_dataset(self.candidate_dir, self.baseline_dir)

    def test_rejected_changed_group(self) -> None:
        cand_manifest_file = self.candidate_dir / "manifest.json"
        rows = json.loads(cand_manifest_file.read_bytes().decode("utf-8"))
        rows[0]["group"] = "different_group"
        cand_manifest_file.write_bytes(json.dumps(rows).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "changed invariant attribute 'group'"):
            validate_training_dataset(self.candidate_dir, self.baseline_dir)

    def test_rejected_holdout_label_change(self) -> None:
        # Modify val label file
        val_lbl = self.candidate_dir / "labels/val/v1.txt"
        val_lbl.write_bytes(b"1 0.700000 0.700000 0.200000 0.200000\n")
        with self.assertRaisesRegex(ValueError, r"Holdout label bytes changed on disk for v1 \(val\)"):
            validate_training_dataset(self.candidate_dir, self.baseline_dir)

    def test_rejected_stale_baseline_hash(self) -> None:
        summary_file = self.candidate_dir / "revision-summary.json"
        summary = json.loads(summary_file.read_bytes().decode("utf-8"))
        summary["source_manifest_sha256"] = "f" * 64
        summary_file.write_bytes(json.dumps(summary).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "source_manifest_sha256 does not match actual baseline manifest SHA"):
            validate_training_dataset(self.candidate_dir, self.baseline_dir)

    def test_rejected_missing_provenance(self) -> None:
        (self.candidate_dir / "revision-summary.json").unlink()
        with self.assertRaises(FileNotFoundError):
            validate_training_dataset(self.candidate_dir, self.baseline_dir)

    def test_rejected_unreviewed_train_label_changes(self) -> None:
        # Change t2 label (which is not in review-changes)
        t2_lbl = self.candidate_dir / "labels/train/t2.txt"
        t2_lbl.write_bytes(b"0 0.600000 0.600000 0.200000 0.200000\n")
        with self.assertRaisesRegex(ValueError, "Unreviewed train label bytes changed on disk for t2"):
            validate_training_dataset(self.candidate_dir, self.baseline_dir)

    def test_rejected_bbox_drift_or_token_corruption(self) -> None:
        # In t1 label, change bounding box coordinate 0.100000 to 0.150000 (drift)
        t1_lbl = self.candidate_dir / "labels/train/t1.txt"
        drifted = b"1 0.150000 0.200000 0.300000 0.400000\n1 0.500000 0.500000 0.100000 0.100000\n"
        t1_lbl.write_bytes(drifted)
        with self.assertRaisesRegex(ValueError, "do not match expected reconstruction.*bbox drift"):
            validate_training_dataset(self.candidate_dir, self.baseline_dir)

    def test_crlf_and_mixed_newline_exact_acceptance_and_drift_rejection(self) -> None:
        """Verify exact-byte acceptance for true CRLF and mixed LF+CRLF, and newline-only drift rejection."""
        crlf_root = self.tmp_root / "crlf_workspace"
        ds_root = crlf_root / "datasets"
        ds_root.mkdir(parents=True, exist_ok=True)
        base_dir = ds_root / "shwd_reviewed_v11"
        cand_dir = ds_root / "shwd_reviewed_v12_candidate"

        for d in (base_dir, cand_dir):
            for s in ("train", "val", "test"):
                (d / f"images/{s}").mkdir(parents=True, exist_ok=True)
                (d / f"labels/{s}").mkdir(parents=True, exist_ok=True)

        # Labels with true CRLF and mixed LF+CRLF
        # t1: pure CRLF (\r\n)
        t1_base_bytes = b"0 0.100000 0.200000 0.300000 0.400000\r\n1 0.500000 0.500000 0.100000 0.100000\r\n"
        t1_cand_bytes = b"1 0.100000 0.200000 0.300000 0.400000\r\n1 0.500000 0.500000 0.100000 0.100000\r\n"

        # t2: mixed CRLF and LF (line 1 \r\n, line 2 \n)
        t2_base_bytes = b"1 0.600000 0.600000 0.200000 0.200000\r\n0 0.650000 0.650000 0.100000 0.100000\n"
        t2_cand_bytes = b"1 0.600000 0.600000 0.200000 0.200000\r\n1 0.650000 0.650000 0.100000 0.100000\n"

        # v1: holdout pure CRLF
        v1_bytes = b"0 0.700000 0.700000 0.200000 0.200000\r\n"
        # s1: holdout pure LF
        s1_bytes = b"1 0.800000 0.800000 0.200000 0.200000\n"

        records = [
            ("t1", "train", "g1", t1_base_bytes, t1_cand_bytes, {"0": 1, "1": 1}, {"0": 0, "1": 2}),
            ("t2", "train", "g2", t2_base_bytes, t2_cand_bytes, {"0": 1, "1": 1}, {"0": 0, "1": 2}),
            ("v1", "val", "g3", v1_bytes, v1_bytes, {"0": 1, "1": 0}, {"0": 1, "1": 0}),
            ("s1", "test", "g4", s1_bytes, s1_bytes, {"0": 0, "1": 1}, {"0": 0, "1": 1}),
        ]

        base_manifest_rows = []
        cand_manifest_rows = []

        for rid, split, grp, b_bytes, c_bytes, b_cnt, c_cnt in records:
            img_rel = f"images/{split}/{rid}.jpg"
            lbl_rel = f"labels/{split}/{rid}.txt"
            img_bytes = f"crlf-img-{rid}".encode("utf-8")
            img_sha = _sha(img_bytes)

            (base_dir / img_rel).write_bytes(img_bytes)
            (base_dir / lbl_rel).write_bytes(b_bytes)
            b_lbl_sha = _sha(b_bytes)

            (cand_dir / img_rel).write_bytes(img_bytes)
            (cand_dir / lbl_rel).write_bytes(c_bytes)
            c_lbl_sha = _sha(c_bytes)

            base_manifest_rows.append({
                "id": rid, "split": split, "group": grp,
                "image": img_rel, "sha256": img_sha,
                "label": lbl_rel, "label_sha256": b_lbl_sha,
                "class_counts": b_cnt,
            })
            cand_manifest_rows.append({
                "id": rid, "split": split, "group": grp,
                "image": img_rel, "sha256": img_sha,
                "label": lbl_rel, "label_sha256": c_lbl_sha,
                "class_counts": c_cnt,
            })

        (base_dir / "manifest.json").write_bytes(json.dumps(base_manifest_rows, indent=2).encode("utf-8"))
        base_manifest_sha = sha256_file(base_dir / "manifest.json")
        (cand_dir / "manifest.json").write_bytes(json.dumps(cand_manifest_rows, indent=2).encode("utf-8"))

        changes = [
            {
                "imageId": "t1",
                "lineNumber": 1,
                "expectedOldClass": 0,
                "newClass": 1,
                "sourceImageSha256": [r for r in base_manifest_rows if r["id"] == "t1"][0]["sha256"],
                "sourceLabelSha256": [r for r in base_manifest_rows if r["id"] == "t1"][0]["label_sha256"],
                "reason": "Correct hat to person",
                "reviewEvidence": "evidence_t1.jpg",
            },
            {
                "imageId": "t2",
                "lineNumber": 2,
                "expectedOldClass": 0,
                "newClass": 1,
                "sourceImageSha256": [r for r in base_manifest_rows if r["id"] == "t2"][0]["sha256"],
                "sourceLabelSha256": [r for r in base_manifest_rows if r["id"] == "t2"][0]["label_sha256"],
                "reason": "Correct hat to person line 2",
                "reviewEvidence": "evidence_t2.jpg",
            },
        ]

        changes_payload = {
            "version": 1,
            "sourceManifestSha256": base_manifest_sha,
            "reviewPatchSha256": PATCH_SHA,
            "reviewAuthority": "ai-coordinator",
            "reviewState": "candidate",
            "totalChanges": 2,
            "changes": changes,
        }
        (cand_dir / "review-changes.json").write_bytes(json.dumps(changes_payload, indent=2).encode("utf-8"))

        summary_payload = {
            "candidate": True,
            "source_untouched": True,
            "source_manifest_sha256": base_manifest_sha,
            "review_patch_sha256": PATCH_SHA,
            "changed_train_images_count": 2,
            "changed_boxes_count": 2,
            "class_transitions": {"0_to_1": 2, "1_to_0": 0},
            "image_counts": {"train": 2, "val": 1, "test": 1, "total": 4},
            "untouched_val_test_label_hashes": True,
        }
        (cand_dir / "revision-summary.json").write_bytes(json.dumps(summary_payload, indent=2).encode("utf-8"))

        # 1. Exact-byte acceptance with true CRLF and mixed CRLF+LF
        lineage = validate_training_dataset(cand_dir, base_dir)
        self.assertFalse(lineage["isBaseline"])
        self.assertEqual(lineage["changedTrainImagesCount"], 2)
        self.assertEqual(lineage["changedBoxesCount"], 2)

        # 2. Unauthorized newline-only drift in pure CRLF candidate label (CRLF -> LF)
        cand_t1_lbl = cand_dir / "labels/train/t1.txt"
        cand_t1_lbl.write_bytes(b"1 0.100000 0.200000 0.300000 0.400000\n1 0.500000 0.500000 0.100000 0.100000\n")
        with self.assertRaisesRegex(ValueError, "Candidate label bytes for t1 do not match expected reconstruction"):
            validate_training_dataset(cand_dir, base_dir)
        cand_t1_lbl.write_bytes(t1_cand_bytes)

        # 3. Unauthorized newline-only drift in mixed CRLF+LF candidate label (mixed -> pure CRLF)
        cand_t2_lbl = cand_dir / "labels/train/t2.txt"
        cand_t2_lbl.write_bytes(b"1 0.600000 0.600000 0.200000 0.200000\r\n1 0.650000 0.650000 0.100000 0.100000\r\n")
        with self.assertRaisesRegex(ValueError, "Candidate label bytes for t2 do not match expected reconstruction"):
            validate_training_dataset(cand_dir, base_dir)
        cand_t2_lbl.write_bytes(t2_cand_bytes)

        # 4. Unauthorized newline-only drift in holdout label (CRLF -> LF)
        cand_v1_lbl = cand_dir / "labels/val/v1.txt"
        cand_v1_lbl.write_bytes(b"0 0.700000 0.700000 0.200000 0.200000\n")
        with self.assertRaisesRegex(ValueError, r"Holdout label bytes changed on disk for v1 \(val\)"):
            validate_training_dataset(cand_dir, base_dir)
        cand_v1_lbl.write_bytes(v1_bytes)

    def test_rejected_symlink_or_outside_datasets_root(self) -> None:
        outside_dir = self.tmp_root / "other_datasets/custom"
        outside_dir.mkdir(parents=True, exist_ok=True)
        with self.assertRaisesRegex(ValueError, "must be located under workspace datasets root"):
            validate_training_dataset(outside_dir, self.baseline_dir)

    def test_runner_dataset_arg_preserves_defaults(self) -> None:
        from scripts.train_balanced_v11 import parse_args, ROOT
        default_args = parse_args(["--name", "exp1"])
        self.assertEqual(default_args.dataset.resolve(), (ROOT / "datasets/shwd_reviewed_v11").resolve())

        custom_args = parse_args(["--name", "exp1", "--dataset", "datasets/custom"])
        self.assertEqual(custom_args.dataset, Path("datasets/custom"))

    def test_chained_semantic_parent_to_image_geometry_revision(self) -> None:
        """Verify full lineage chaining: baseline -> semantic candidate -> geometry candidate."""
        from PIL import Image
        from scripts.prepare_train_image_revision import prepare_train_image_revision

        # Create genuine images for baseline and candidate
        for d in (self.baseline_dir, self.candidate_dir):
            for r in ("t1", "t2"):
                p = d / f"images/train/{r}.jpg"
                img = Image.new("RGB", (64, 64), color=(10, 20, 30))
                img.save(p, format="JPEG")
            for r in ("v1",):
                p = d / f"images/val/{r}.jpg"
                img = Image.new("RGB", (64, 64), color=(40, 50, 60))
                img.save(p, format="JPEG")
            for r in ("s1",):
                p = d / f"images/test/{r}.jpg"
                img = Image.new("RGB", (64, 64), color=(70, 80, 90))
                img.save(p, format="JPEG")

        # Update baseline and candidate manifest hashes and dimensions
        base_manifest_file = self.baseline_dir / "manifest.json"
        base_rows = json.loads(base_manifest_file.read_text(encoding="utf-8"))
        for r in base_rows:
            p = self.baseline_dir / r["image"]
            r["sha256"] = sha256_file(p)
            r["width"] = 64
            r["height"] = 64
        base_manifest_file.write_text(json.dumps(base_rows, indent=2) + "\n", encoding="utf-8")
        base_manifest_sha = sha256_file(base_manifest_file)

        cand_manifest_file = self.candidate_dir / "manifest.json"
        cand_rows = json.loads(cand_manifest_file.read_text(encoding="utf-8"))
        for r in cand_rows:
            p = self.candidate_dir / r["image"]
            r["sha256"] = sha256_file(p)
            r["width"] = 64
            r["height"] = 64
        cand_manifest_file.write_text(json.dumps(cand_rows, indent=2) + "\n", encoding="utf-8")
        cand_manifest_sha = sha256_file(cand_manifest_file)

        # Update candidate summary and changes with accurate hashes
        sum_file = self.candidate_dir / "revision-summary.json"
        summary = json.loads(sum_file.read_text(encoding="utf-8"))
        summary["source_manifest_sha256"] = base_manifest_sha
        sum_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        ch_file = self.candidate_dir / "review-changes.json"
        ch = json.loads(ch_file.read_text(encoding="utf-8"))
        ch["sourceManifestSha256"] = base_manifest_sha
        ch["changes"][0]["sourceImageSha256"] = [r["sha256"] for r in base_rows if r["id"] == "t1"][0]
        ch_file.write_text(json.dumps(ch, indent=2) + "\n", encoding="utf-8")

        # Create original raw 128x128 image and single crop replacement 64x64 for t2
        sources_dir = self.tmp_root / "geom_sources"
        sources_dir.mkdir(parents=True, exist_ok=True)

        orig_img_path = sources_dir / "raw_orig.png"
        orig_img = Image.new("RGB", (128, 128), color=(150, 150, 150))
        crop_region = Image.new("RGB", (64, 64), color=(11, 22, 33))
        orig_img.paste(crop_region, (5, 5))
        orig_img.save(orig_img_path, format="PNG")
        orig_sha = sha256_file(orig_img_path)

        rep_img_path = sources_dir / "rep_t2.png"
        crop_region.save(rep_img_path, format="PNG")
        rep_sha = sha256_file(rep_img_path)

        t2_cand_row = [r for r in cand_rows if r["id"] == "t2"][0]
        review_patch = {
            "version": 1,
            "source_manifest_sha256": cand_manifest_sha,
            "review_state": "candidate",
            "records": [
                {
                    "image_id": "t2",
                    "old_image_sha256": t2_cand_row["sha256"],
                    "replacement_image": str(rep_img_path.resolve()),
                    "replacement_sha256": rep_sha,
                    "label_sha256": t2_cand_row["label_sha256"],
                    "original_image": str(orig_img_path.resolve()),
                    "original_image_sha256": orig_sha,
                    "crop_xyxy": [5, 5, 69, 69],
                    "decision": "approved_geometry_correction",
                    "reason": "Geometry fix chained onto semantic candidate",
                }
            ],
        }
        patch_file = sources_dir / "geom_patch.json"
        patch_file.write_text(json.dumps(review_patch, indent=2) + "\n", encoding="utf-8")

        geom_cand_dir = self.tmp_root / "datasets/shwd_reviewed_v12_chained_geom"
        prepare_train_image_revision(
            dataset=self.candidate_dir,
            baseline=self.baseline_dir,
            review=patch_file,
            output=geom_cand_dir,
            root=self.tmp_root,
        )

        lineage = validate_training_dataset(geom_cand_dir, self.baseline_dir)
        self.assertFalse(lineage["isBaseline"])
        self.assertEqual(lineage["changedTrainPixelImagesCount"], 1)
        self.assertEqual(lineage["changedBoxesCount"], 1)  # Retained from semantic parent!
        self.assertEqual(lineage["classTransitions"], {"0_to_1": 1, "1_to_0": 0})
        self.assertEqual(lineage["parentManifestSha256"], cand_manifest_sha)
        self.assertEqual(lineage["revisionKind"], "train_image_geometry_v1")

    def test_lineage_depth_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "Lineage validation depth exceeded max 4"):
            validate_training_dataset(
                self.candidate_dir,
                self.baseline_dir,
                _seen=(Path("d1"), Path("d2"), Path("d3"), Path("d4")),
            )


if __name__ == "__main__":
    unittest.main()
