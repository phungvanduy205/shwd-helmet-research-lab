"""Unit tests for summarize_v11_cached_predictions.py.

Synthetic test fixtures only. Tests matching logic, error handling, path protection,
size bins, provenance partitions, and edge conditions without relying on production weights
or production manifest digest.
"""

import json
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image

from scripts.summarize_v11_cached_predictions import (
    classify_size_bin,
    compute_iou,
    compute_sha256,
    load_and_validate_manifest,
    main,
    run_diagnosis,
)


def create_synthetic_fixture(
    base_dir: Path,
    images: list,
    predictions: list,
    corrupt_image_hash: bool = False,
    corrupt_label_hash: bool = False,
    corrupt_weights_hash: bool = False,
    summary_override: dict = None,
) -> dict:
    """Create a fully self-contained synthetic dataset, predictions, and summary fixture."""
    dataset_dir = base_dir / "dataset"
    images_val_dir = dataset_dir / "images" / "val"
    labels_val_dir = dataset_dir / "labels" / "val"
    images_val_dir.mkdir(parents=True, exist_ok=True)
    labels_val_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    for img_info in images:
        fname = img_info["file_name"]
        w = img_info.get("width", 100)
        h = img_info.get("height", 100)

        # Create PIL Image
        img_path = images_val_dir / fname
        img = Image.new("RGB", (w, h), color=(100, 150, 200))
        img.save(img_path)

        # Create YOLO label
        stem = Path(fname).stem
        lbl_path = labels_val_dir / f"{stem}.txt"
        lbl_lines = []
        for ann in img_info.get("labels", []):
            # ann: (cls_id, xc, yc, bw, bh)
            lbl_lines.append(f"{ann[0]} {ann[1]:.6f} {ann[2]:.6f} {ann[3]:.6f} {ann[4]:.6f}")

        with open(lbl_path, "w", encoding="utf-8") as lf:
            lf.write("\n".join(lbl_lines) + ("\n" if lbl_lines else ""))

        img_sha = compute_sha256(img_path)
        lbl_sha = compute_sha256(lbl_path)

        if corrupt_image_hash:
            img_sha = "0" * 64
        if corrupt_label_hash:
            lbl_sha = "0" * 64

        manifest_rows.append({
            "id": img_info.get("id", len(manifest_rows) + 1),
            "split": img_info.get("split", "val"),
            "image": str(img_path),
            "label": str(lbl_path),
            "width": w,
            "height": h,
            "sha256": img_sha,
            "label_sha256": lbl_sha,
            "provenance": {
                "source": img_info.get("source", "test_source"),
                "inherited_provenance": img_info.get("inherited_provenance", {}),
            },
            "class_counts": img_info.get("class_counts", {"0": 0, "1": 0}),
        })

    manifest_path = dataset_dir / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest_rows, mf, indent=2)

    # Weights file
    weights_path = base_dir / "dummy_weights.pt"
    with open(weights_path, "wb") as wf:
        wf.write(b"SYNTHETIC_WEIGHTS_CONTENT_1234567890")
    weights_sha = compute_sha256(weights_path)
    if corrupt_weights_hash:
        weights_sha = "1" * 64

    # Summary file
    summary_data = {
        "weights": str(weights_path),
        "weightsSha256": weights_sha,
        "dataset": str(manifest_path),
        "datasetData": "synthetic",
        "split": "val",
        "imgsz": 640,
        "device": "cpu",
        "metrics": {"mAP50": 0.8},
        "perClass": {"hat": 0.8, "person": 0.8},
        "speed": {"inference": 5.0},
    }
    if summary_override:
        summary_data.update(summary_override)

    summary_path = base_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(summary_data, sf, indent=2)

    # Predictions file
    predictions_path = base_dir / "predictions.json"
    with open(predictions_path, "w", encoding="utf-8") as pf:
        json.dump(predictions, pf, indent=2)

    return {
        "dataset": str(manifest_path),
        "dataset_dir": str(dataset_dir),
        "predictions": str(predictions_path),
        "summary": str(summary_path),
        "weights": str(weights_path),
    }


class TestSummarizeV11CachedPredictions(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp(prefix="test_summarize_v11_"))

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_filename_mapping_numeric_id_collision(self):
        """Image ID numeric collision: file_name must strictly govern matching, not image_id."""
        # Manifest:
        # id=1 is "img_b.jpg" (hat)
        # id=2 is "img_a.jpg" (person)
        images = [
            {
                "id": 1,
                "file_name": "img_b.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.5, 0.5, 0.2, 0.2)],  # class 0 -> cat 1 (hat)
            },
            {
                "id": 2,
                "file_name": "img_a.jpg",
                "width": 100,
                "height": 100,
                "labels": [(1, 0.5, 0.5, 0.2, 0.2)],  # class 1 -> cat 2 (person)
            },
        ]
        # Prediction:
        # image_id=1, but file_name="img_a.jpg", category_id=2 (person)
        preds = [
            {
                "image_id": 1,
                "file_name": "img_a.jpg",
                "category_id": 2,
                "bbox": [40.0, 40.0, 20.0, 20.0],
                "score": 0.9,
            }
        ]
        f = create_synthetic_fixture(self.test_dir, images, preds)
        out_dir = self.test_dir / "output"
        res = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir),
            confidence=0.35,
            enforce_fixed_manifest=False,
        )

        # Resolved by file_name: matches img_a.jpg (person)
        self.assertEqual(res["metrics"]["per_class"]["person"]["tp"], 1)
        self.assertEqual(res["metrics"]["per_class"]["hat"]["tp"], 0)

    def test_missing_and_unknown_filename_fails(self):
        """Missing file_name or unknown file_name must fail before output creation."""
        images = [
            {
                "id": 1,
                "file_name": "valid.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.5, 0.5, 0.2, 0.2)],
            }
        ]

        # Case 1: Missing file_name key
        f1 = create_synthetic_fixture(
            self.test_dir / "case1",
            images,
            [{"category_id": 1, "bbox": [40, 40, 20, 20], "score": 0.9}],
        )
        out1 = self.test_dir / "out1"
        with self.assertRaises(ValueError) as ctx:
            run_diagnosis(
                dataset=f1["dataset"],
                predictions=f1["predictions"],
                summary=f1["summary"],
                output=str(out1),
                enforce_fixed_manifest=False,
            )
        self.assertIn("file_name", str(ctx.exception))
        self.assertFalse(out1.exists())

        # Case 2: Unknown file_name
        f2 = create_synthetic_fixture(
            self.test_dir / "case2",
            images,
            [{"file_name": "non_existent.jpg", "category_id": 1, "bbox": [40, 40, 20, 20], "score": 0.9}],
        )
        out2 = self.test_dir / "out2"
        with self.assertRaises(ValueError) as ctx:
            run_diagnosis(
                dataset=f2["dataset"],
                predictions=f2["predictions"],
                summary=f2["summary"],
                output=str(out2),
                enforce_fixed_manifest=False,
            )
        self.assertIn("unknown file_name", str(ctx.exception))
        self.assertFalse(out2.exists())

    def test_invalid_class_nan_and_box_fail(self):
        """Invalid class, NaN score/bbox, or invalid bbox dimensions must fail."""
        images = [
            {
                "id": 1,
                "file_name": "valid.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.5, 0.5, 0.2, 0.2)],
            }
        ]

        bad_cases = [
            {"category_id": 3, "bbox": [10, 10, 20, 20], "score": 0.8},
            {"category_id": 0, "bbox": [10, 10, 20, 20], "score": 0.8},
            {"category_id": "1", "bbox": [10, 10, 20, 20], "score": 0.8},
            {"category_id": 1, "bbox": [10, 10, 20, 20], "score": float("nan")},
            {"category_id": 1, "bbox": [10, 10, 20, 20], "score": 1.5},
            {"category_id": 1, "bbox": [10, 10, float("nan"), 20], "score": 0.8},
            {"category_id": 1, "bbox": [10, 10, -5, 20], "score": 0.8},
            {"category_id": 1, "bbox": [10, 10, 20], "score": 0.8},
        ]

        for idx, bad_pred in enumerate(bad_cases):
            pred_list = [{"file_name": "valid.jpg", **bad_pred}]
            sub_dir = self.test_dir / f"bad_{idx}"
            f = create_synthetic_fixture(sub_dir, images, pred_list)
            out_d = sub_dir / "out"
            with self.assertRaises(ValueError):
                run_diagnosis(
                    dataset=f["dataset"],
                    predictions=f["predictions"],
                    summary=f["summary"],
                    output=str(out_d),
                    enforce_fixed_manifest=False,
                )
            self.assertFalse(out_d.exists())

    def test_duplicate_same_head_predictions_count_fp(self):
        """Two predictions for the same head: first matches TP, second must be counted as FP."""
        images = [
            {
                "id": 1,
                "file_name": "head.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.5, 0.5, 0.2, 0.2)],  # 1 hat GT
            }
        ]
        # Two predictions on the same head bbox
        preds = [
            {
                "file_name": "head.jpg",
                "category_id": 1,
                "bbox": [40.0, 40.0, 20.0, 20.0],
                "score": 0.95,
            },
            {
                "file_name": "head.jpg",
                "category_id": 1,
                "bbox": [40.0, 40.0, 20.0, 20.0],
                "score": 0.85,
            },
        ]
        f = create_synthetic_fixture(self.test_dir, images, preds)
        out_dir = self.test_dir / "output"
        res = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir),
            confidence=0.35,
            enforce_fixed_manifest=False,
        )

        hat_m = res["metrics"]["per_class"]["hat"]
        self.assertEqual(hat_m["tp"], 1)
        self.assertEqual(hat_m["fp"], 1)
        self.assertEqual(hat_m["fn"], 0)
        self.assertAlmostEqual(hat_m["precision"], 0.5)
        self.assertAlmostEqual(hat_m["recall"], 1.0)

    def test_wrong_class_counts_localization_but_not_class_hit(self):
        """A wrong-class prediction with IoU >= 0.5 is a localization hit but class FN plus FP."""
        images = [
            {
                "id": 1,
                "file_name": "scene.jpg",
                "width": 100,
                "height": 100,
                "labels": [(1, 0.5, 0.5, 0.2, 0.2)],  # 1 person GT (category 2)
            }
        ]
        # Prediction predicts hat (category 1) at identical coordinates
        preds = [
            {
                "file_name": "scene.jpg",
                "category_id": 1,
                "bbox": [40.0, 40.0, 20.0, 20.0],
                "score": 0.90,
            }
        ]
        f = create_synthetic_fixture(self.test_dir, images, preds)
        out_dir = self.test_dir / "output"
        res = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir),
            confidence=0.35,
            enforce_fixed_manifest=False,
        )

        # Class aware: Hat had 1 pred, 0 GT -> FP=1. Person had 1 GT, 0 pred -> FN=1.
        self.assertEqual(res["metrics"]["per_class"]["hat"]["fp"], 1)
        self.assertEqual(res["metrics"]["per_class"]["hat"]["tp"], 0)
        self.assertEqual(res["metrics"]["per_class"]["person"]["fn"], 1)
        self.assertEqual(res["metrics"]["per_class"]["person"]["tp"], 0)

        # Localization aware: IoU=1.0 >= 0.5 -> localization hit!
        loc = res["localization"]
        self.assertEqual(loc["gt_count"], 1)
        self.assertEqual(loc["matched_count"], 1)
        self.assertAlmostEqual(loc["recall"], 1.0)

    def test_two_distinct_adjacent_heads_both_match(self):
        """Two distinct adjacent heads with separate predictions must both match as TP."""
        images = [
            {
                "id": 1,
                "file_name": "two_heads.jpg",
                "width": 100,
                "height": 100,
                "labels": [
                    (0, 0.2, 0.2, 0.2, 0.2),  # Head 1 at [10, 10, 20, 20]
                    (0, 0.5, 0.2, 0.2, 0.2),  # Head 2 at [40, 10, 20, 20]
                ],
            }
        ]
        preds = [
            {
                "file_name": "two_heads.jpg",
                "category_id": 1,
                "bbox": [10.0, 10.0, 20.0, 20.0],
                "score": 0.92,
            },
            {
                "file_name": "two_heads.jpg",
                "category_id": 1,
                "bbox": [40.0, 10.0, 20.0, 20.0],
                "score": 0.88,
            },
        ]
        f = create_synthetic_fixture(self.test_dir, images, preds)
        out_dir = self.test_dir / "output"
        res = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir),
            confidence=0.35,
            enforce_fixed_manifest=False,
        )

        hat_m = res["metrics"]["per_class"]["hat"]
        self.assertEqual(hat_m["tp"], 2)
        self.assertEqual(hat_m["fp"], 0)
        self.assertEqual(hat_m["fn"], 0)
        self.assertAlmostEqual(hat_m["recall"], 1.0)
        self.assertAlmostEqual(hat_m["precision"], 1.0)

    def test_size_boundary_16_and_32(self):
        """Size bins: min(w, h): <16 tiny, [16, 32) small, >=32 larger."""
        # Check helper boundaries directly
        self.assertEqual(classify_size_bin(15.999, 25.0), "tiny")
        self.assertEqual(classify_size_bin(16.0, 25.0), "small")
        self.assertEqual(classify_size_bin(31.999, 40.0), "small")
        self.assertEqual(classify_size_bin(32.0, 40.0), "larger")
        self.assertEqual(classify_size_bin(50.0, 15.0), "tiny")
        self.assertEqual(classify_size_bin(50.0, 16.0), "small")
        self.assertEqual(classify_size_bin(50.0, 32.0), "larger")

        # Full diagnosis evaluation on 3 boundaries
        images = [
            {
                "id": 1,
                "file_name": "sizes.jpg",
                "width": 200,
                "height": 200,
                "labels": [
                    # GT 1: width=15, height=20 -> min=15 (<16: tiny), hat
                    (0, 0.1, 0.1, 15.0 / 200.0, 20.0 / 200.0),
                    # GT 2: width=16, height=20 -> min=16 ([16, 32): small), hat
                    (0, 0.3, 0.1, 16.0 / 200.0, 20.0 / 200.0),
                    # GT 3: width=32, height=40 -> min=32 (>=32: larger), person
                    (1, 0.6, 0.3, 32.0 / 200.0, 40.0 / 200.0),
                ],
            }
        ]
        # Predict all 3 exactly
        preds = [
            {"file_name": "sizes.jpg", "category_id": 1, "bbox": [12.5, 10.0, 15.0, 20.0], "score": 0.9},
            {"file_name": "sizes.jpg", "category_id": 1, "bbox": [52.0, 10.0, 16.0, 20.0], "score": 0.9},
            {"file_name": "sizes.jpg", "category_id": 2, "bbox": [104.0, 40.0, 32.0, 40.0], "score": 0.9},
        ]
        f = create_synthetic_fixture(self.test_dir, images, preds)
        out_dir = self.test_dir / "output"
        res = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir),
            confidence=0.35,
            enforce_fixed_manifest=False,
        )

        bins = res["size_bins"]
        self.assertEqual(bins["tiny"]["hat"]["gt_count"], 1)
        self.assertEqual(bins["tiny"]["hat"]["class_matched_count"], 1)
        self.assertAlmostEqual(bins["tiny"]["hat"]["class_recall"], 1.0)

        self.assertEqual(bins["small"]["hat"]["gt_count"], 1)
        self.assertEqual(bins["small"]["hat"]["class_matched_count"], 1)
        self.assertAlmostEqual(bins["small"]["hat"]["class_recall"], 1.0)

        self.assertEqual(bins["larger"]["person"]["gt_count"], 1)
        self.assertEqual(bins["larger"]["person"]["class_matched_count"], 1)
        self.assertAlmostEqual(bins["larger"]["person"]["class_recall"], 1.0)

        self.assertEqual(bins["tiny"]["localization"]["gt_count"], 1)
        self.assertEqual(bins["small"]["localization"]["gt_count"], 1)
        self.assertEqual(bins["larger"]["localization"]["gt_count"], 1)

    def test_empty_predictions_recall0_with_precision_none(self):
        """Empty predictions list is valid: recall=0.0, precision=None, macro_p=None, min_pr=None."""
        images = [
            {
                "id": 1,
                "file_name": "img.jpg",
                "width": 100,
                "height": 100,
                "labels": [
                    (0, 0.2, 0.2, 0.2, 0.2),  # hat
                    (1, 0.6, 0.6, 0.3, 0.3),  # person
                ],
            }
        ]
        f = create_synthetic_fixture(self.test_dir, images, [])
        out_dir = self.test_dir / "output"
        res = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir),
            confidence=0.35,
            enforce_fixed_manifest=False,
        )

        for cat_name in ("hat", "person"):
            cm = res["metrics"]["per_class"][cat_name]
            self.assertEqual(cm["tp"], 0)
            self.assertEqual(cm["fp"], 0)
            self.assertEqual(cm["fn"], 1)
            self.assertIsNone(cm["precision"])
            self.assertAlmostEqual(cm["recall"], 0.0)
            self.assertIsNone(cm["f1"])

        self.assertIsNone(res["metrics"]["macro_precision"])
        self.assertAlmostEqual(res["metrics"]["macro_recall"], 0.0)
        self.assertIsNone(res["metrics"]["macro_f1"])
        self.assertIsNone(res["metrics"]["min_per_class_precision_recall"])
        self.assertAlmostEqual(res["localization"]["recall"], 0.0)

    def test_per_source_group_partition(self):
        """Per-source group partitioning must strictly sum up to dataset totals."""
        images = [
            {
                "id": 1,
                "file_name": "cam1_a.jpg",
                "source": "camera_site_A",
                "inherited_provenance": {"origin": "site_A_north"},
                "labels": [(0, 0.2, 0.2, 0.2, 0.2)],  # hat
            },
            {
                "id": 2,
                "file_name": "cam1_b.jpg",
                "source": "camera_site_A",
                "inherited_provenance": {"origin": "site_A_south"},
                "labels": [(1, 0.2, 0.2, 0.2, 0.2)],  # person
            },
            {
                "id": 3,
                "file_name": "cam2_a.jpg",
                "source": "camera_site_B",
                "inherited_provenance": {"origin": "site_B_east"},
                "labels": [(0, 0.2, 0.2, 0.2, 0.2)],  # hat
            },
        ]
        preds = [
            # cam1_a: hat TP
            {"file_name": "cam1_a.jpg", "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9},
            # cam1_b: person FP (wrong bbox)
            {"file_name": "cam1_b.jpg", "category_id": 2, "bbox": [70, 70, 20, 20], "score": 0.9},
            # cam2_a: hat TP
            {"file_name": "cam2_a.jpg", "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9},
        ]
        f = create_synthetic_fixture(self.test_dir, images, preds)
        out_dir = self.test_dir / "output"
        res = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir),
            confidence=0.35,
            enforce_fixed_manifest=False,
        )

        pb = res["provenance_breakdown"]
        self.assertEqual(set(pb.keys()), {"camera_site_A", "camera_site_B"})

        # Partition sum invariants
        sum_images = sum(s["image_count"] for s in pb.values())
        sum_gt = sum(s["total_gt"] for s in pb.values())
        sum_hat_tp = sum(s["metrics"]["per_class"]["hat"]["tp"] for s in pb.values())
        sum_person_fp = sum(s["metrics"]["per_class"]["person"]["fp"] for s in pb.values())
        sum_person_fn = sum(s["metrics"]["per_class"]["person"]["fn"] for s in pb.values())

        self.assertEqual(sum_images, res["totals"]["total_images"])
        self.assertEqual(sum_gt, res["totals"]["total_gt"])
        self.assertEqual(sum_hat_tp, res["metrics"]["per_class"]["hat"]["tp"])
        self.assertEqual(sum_person_fp, res["metrics"]["per_class"]["person"]["fp"])
        self.assertEqual(sum_person_fn, res["metrics"]["per_class"]["person"]["fn"])

        # Inherited sources verification
        self.assertEqual(pb["camera_site_A"]["inherited_sources"], ["site_A_north", "site_A_south"])
        self.assertEqual(pb["camera_site_B"]["inherited_sources"], ["site_B_east"])

    def test_different_confidence_changes_counts_without_changing_scores(self):
        """Different confidence thresholds filter counts without altering original prediction scores."""
        images = [
            {
                "id": 1,
                "file_name": "test.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.2, 0.2, 0.2, 0.2)],
            }
        ]
        preds = [
            {"file_name": "test.jpg", "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.80},
            {"file_name": "test.jpg", "category_id": 1, "bbox": [50, 50, 20, 20], "score": 0.40},
            {"file_name": "test.jpg", "category_id": 1, "bbox": [70, 70, 20, 20], "score": 0.20},
        ]
        f = create_synthetic_fixture(self.test_dir, images, preds)

        out_dir_high = self.test_dir / "out_high"
        res_high = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir_high),
            confidence=0.35,
            enforce_fixed_manifest=False,
        )

        out_dir_low = self.test_dir / "out_low"
        res_low = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir_low),
            confidence=0.15,
            enforce_fixed_manifest=False,
        )

        self.assertEqual(res_high["totals"]["total_predictions_evaluated"], 2)
        self.assertEqual(res_low["totals"]["total_predictions_evaluated"], 3)
        self.assertEqual(res_high["totals"]["total_raw_predictions"], 3)
        self.assertEqual(res_low["totals"]["total_raw_predictions"], 3)

        # Confirm scores in input file were not mutated
        with open(f["predictions"], "r", encoding="utf-8") as pf:
            loaded_preds = json.load(pf)
        self.assertEqual([p["score"] for p in loaded_preds], [0.80, 0.40, 0.20])

    def test_altered_hash_and_dimensions_validation(self):
        """Altered image hash, altered label hash, or corrupted weights must fail before output."""
        images = [
            {
                "id": 1,
                "file_name": "test.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.2, 0.2, 0.2, 0.2)],
            }
        ]
        preds = [{"file_name": "test.jpg", "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9}]

        # Corrupted image hash
        f_img = create_synthetic_fixture(self.test_dir / "bad_img", images, preds, corrupt_image_hash=True)
        out_img = self.test_dir / "out_img"
        with self.assertRaises(ValueError) as ctx:
            run_diagnosis(
                dataset=f_img["dataset"],
                predictions=f_img["predictions"],
                summary=f_img["summary"],
                output=str(out_img),
                enforce_fixed_manifest=False,
            )
        self.assertIn("Image SHA-256 altered", str(ctx.exception))
        self.assertFalse(out_img.exists())

        # Corrupted label hash
        f_lbl = create_synthetic_fixture(self.test_dir / "bad_lbl", images, preds, corrupt_label_hash=True)
        out_lbl = self.test_dir / "out_lbl"
        with self.assertRaises(ValueError) as ctx:
            run_diagnosis(
                dataset=f_lbl["dataset"],
                predictions=f_lbl["predictions"],
                summary=f_lbl["summary"],
                output=str(out_lbl),
                enforce_fixed_manifest=False,
            )
        self.assertIn("Label SHA-256 altered", str(ctx.exception))
        self.assertFalse(out_lbl.exists())

        # Corrupted weights hash
        f_wt = create_synthetic_fixture(self.test_dir / "bad_wt", images, preds, corrupt_weights_hash=True)
        out_wt = self.test_dir / "out_wt"
        with self.assertRaises(ValueError) as ctx:
            run_diagnosis(
                dataset=f_wt["dataset"],
                predictions=f_wt["predictions"],
                summary=f_wt["summary"],
                output=str(out_wt),
                enforce_fixed_manifest=False,
            )
        self.assertIn("Current weights SHA-256", str(ctx.exception))
        self.assertFalse(out_wt.exists())

    def test_summary_schema_and_path_overlap_protection(self):
        """Summary schema validation and output overlap protections."""
        images = [
            {
                "id": 1,
                "file_name": "test.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.2, 0.2, 0.2, 0.2)],
            }
        ]
        preds = [{"file_name": "test.jpg", "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9}]

        # Summary missing keys
        f_sum = create_synthetic_fixture(
            self.test_dir / "bad_summary",
            images,
            preds,
            summary_override={"split": "train"},  # Invalid split
        )
        out_sum = self.test_dir / "out_sum"
        with self.assertRaises(ValueError) as ctx:
            run_diagnosis(
                dataset=f_sum["dataset"],
                predictions=f_sum["predictions"],
                summary=f_sum["summary"],
                output=str(out_sum),
                enforce_fixed_manifest=False,
            )
        self.assertIn("Summary split must be 'val'", str(ctx.exception))

        # Output already exists
        f_valid = create_synthetic_fixture(self.test_dir / "valid_setup", images, preds)
        existing_out = self.test_dir / "already_exists"
        existing_out.mkdir()
        with self.assertRaises(FileExistsError):
            run_diagnosis(
                dataset=f_valid["dataset"],
                predictions=f_valid["predictions"],
                summary=f_valid["summary"],
                output=str(existing_out),
                enforce_fixed_manifest=False,
            )

        # Output inside dataset directory
        inside_out = Path(f_valid["dataset_dir"]) / "sub_output"
        with self.assertRaises(ValueError) as ctx:
            run_diagnosis(
                dataset=f_valid["dataset_dir"],
                predictions=f_valid["predictions"],
                summary=f_valid["summary"],
                output=str(inside_out),
                enforce_fixed_manifest=False,
            )
        self.assertIn("inside", str(ctx.exception))

    def test_production_manifest_hash_rejection_on_synthetic_manifest(self):
        """When enforce_fixed_manifest=True, synthetic manifests not matching V11 SHA fail."""
        images = [
            {
                "id": 1,
                "file_name": "test.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.2, 0.2, 0.2, 0.2)],
            }
        ]
        preds = [{"file_name": "test.jpg", "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9}]
        f = create_synthetic_fixture(self.test_dir, images, preds)
        out_dir = self.test_dir / "out_prod_check"
        with self.assertRaises(ValueError) as ctx:
            run_diagnosis(
                dataset=f["dataset"],
                predictions=f["predictions"],
                summary=f["summary"],
                output=str(out_dir),
                enforce_fixed_manifest=True,
            )
        self.assertIn("fa9bada692f2020edb6de63d2ac2a95b781eba5e063797ce1c2707b01e4c545c", str(ctx.exception))
        self.assertFalse(out_dir.exists())

    def test_json_allow_nan_false_and_csv_generation(self):
        """Output summary.json must serialize with allow_nan=False and summary.csv must exist."""
        images = [
            {
                "id": 1,
                "file_name": "img.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.2, 0.2, 0.2, 0.2)],
            }
        ]
        preds = [{"file_name": "img.jpg", "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.8}]
        f = create_synthetic_fixture(self.test_dir, images, preds)
        out_dir = self.test_dir / "out_json_test"
        res = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir),
            confidence=0.35,
            enforce_fixed_manifest=False,
        )

        out_json = out_dir / "summary.json"
        out_csv = out_dir / "summary.csv"
        self.assertTrue(out_json.is_file())
        self.assertTrue(out_csv.is_file())

        with open(out_json, "r", encoding="utf-8") as jf:
            loaded_json = json.load(jf)

        # Check required fields
        self.assertEqual(loaded_json["selection_scope"], "Validation diagnosis; not independent Test or web/camera performance")
        self.assertEqual(loaded_json["source_split"], "val")
        self.assertAlmostEqual(loaded_json["confidence_threshold"], 0.35)
        self.assertAlmostEqual(loaded_json["iou_threshold"], 0.5)

        # Read CSV and check row headers
        with open(out_csv, "r", encoding="utf-8") as cf:
            csv_lines = cf.readlines()
        self.assertGreaterEqual(len(csv_lines), 2)
        self.assertTrue(csv_lines[0].startswith("section,name,gt_total"))

    def test_zero_area_predictions_policy_and_behavior(self):
        """Zero width/height/both permitted in predictions: FP if >= conf, ignored if < conf, no GT match."""
        images = [
            {
                "id": 1,
                "file_name": "zero_test.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.5, 0.5, 0.2, 0.2)],  # 1 hat GT at [40, 40, 20, 20]
            }
        ]
        # 6 zero-area predictions:
        # 3 above threshold (score >= 0.35): zero-width, zero-height, both-zero
        # 3 below threshold (score < 0.35): zero-width, zero-height, both-zero
        preds = [
            {"file_name": "zero_test.jpg", "category_id": 1, "bbox": [40.0, 40.0, 0.0, 20.0], "score": 0.90},   # zero width, above
            {"file_name": "zero_test.jpg", "category_id": 2, "bbox": [40.0, 40.0, 20.0, 0.0], "score": 0.85},   # zero height, above
            {"file_name": "zero_test.jpg", "category_id": 1, "bbox": [40.0, 40.0, 0.0, 0.0], "score": 0.80},    # both zero, above
            {"file_name": "zero_test.jpg", "category_id": 1, "bbox": [40.0, 40.0, 0.0, 20.0], "score": 0.20},   # zero width, below
            {"file_name": "zero_test.jpg", "category_id": 2, "bbox": [40.0, 40.0, 20.0, 0.0], "score": 0.15},   # zero height, below
            {"file_name": "zero_test.jpg", "category_id": 1, "bbox": [40.0, 40.0, 0.0, 0.0], "score": 0.10},    # both zero, below
        ]
        f = create_synthetic_fixture(self.test_dir, images, preds)

        # Record exact bytes before run_diagnosis
        with open(f["predictions"], "rb") as pf:
            pred_bytes_before = pf.read()

        out_dir = self.test_dir / "out_zero_area"
        res = run_diagnosis(
            dataset=f["dataset"],
            predictions=f["predictions"],
            summary=f["summary"],
            output=str(out_dir),
            confidence=0.35,
            enforce_fixed_manifest=False,
        )

        # Source bytes must be strictly unchanged
        with open(f["predictions"], "rb") as pf:
            pred_bytes_after = pf.read()
        self.assertEqual(pred_bytes_before, pred_bytes_after)

        # Check summary JSON fields
        out_json = out_dir / "summary.json"
        with open(out_json, "r", encoding="utf-8") as jf:
            loaded_json = json.load(jf)

        self.assertIn("zero_area_policy", loaded_json)
        self.assertTrue(len(loaded_json["zero_area_policy"]) > 0)
        self.assertEqual(loaded_json["totals"]["total_raw_predictions"], 6)
        self.assertEqual(loaded_json["totals"]["total_predictions_evaluated"], 3)
        self.assertEqual(loaded_json["totals"]["raw_zero_area_predictions"], 6)
        self.assertEqual(loaded_json["totals"]["evaluated_zero_area_predictions"], 3)

        # Metrics check:
        # Hat had 1 GT. Evaluated preds: 2 hat preds (Pred 1 & Pred 3) -> both fail match (IoU=0).
        # Hat TP=0, FP=2, FN=1, recall=0.0, precision=0.0
        hat_m = loaded_json["metrics"]["per_class"]["hat"]
        self.assertEqual(hat_m["tp"], 0)
        self.assertEqual(hat_m["fp"], 2)
        self.assertEqual(hat_m["fn"], 1)
        self.assertAlmostEqual(hat_m["precision"], 0.0)
        self.assertAlmostEqual(hat_m["recall"], 0.0)

        # Person had 0 GT. Evaluated preds: 1 person pred (Pred 2) -> FP=1, TP=0, FN=0.
        person_m = loaded_json["metrics"]["per_class"]["person"]
        self.assertEqual(person_m["tp"], 0)
        self.assertEqual(person_m["fp"], 1)
        self.assertEqual(person_m["fn"], 0)
        self.assertIsNone(person_m["precision"])  # 0 GT -> precision None per schema

        # Below-threshold predictions (Preds 4, 5, 6) were NOT evaluated as FP
        self.assertEqual(hat_m["fp"] + person_m["fp"], 3)

        # Localization: zero-area predictions never matched GT
        loc = loaded_json["localization"]
        self.assertEqual(loc["gt_count"], 1)
        self.assertEqual(loc["matched_count"], 0)
        self.assertAlmostEqual(loc["recall"], 0.0)

    def test_continued_negative_dimension_rejection_and_gt_zero_rejection(self):
        """Negative prediction dimensions and zero/negative GT dimensions must continue to fail."""
        images = [
            {
                "id": 1,
                "file_name": "neg_test.jpg",
                "width": 100,
                "height": 100,
                "labels": [(0, 0.5, 0.5, 0.2, 0.2)],
            }
        ]

        # Negative dimensions in predictions (above and below threshold)
        neg_preds = [
            {"file_name": "neg_test.jpg", "category_id": 1, "bbox": [10, 10, -1.0, 20], "score": 0.9},
            {"file_name": "neg_test.jpg", "category_id": 1, "bbox": [10, 10, 20, -0.5], "score": 0.9},
            {"file_name": "neg_test.jpg", "category_id": 1, "bbox": [10, 10, -1.0, 20], "score": 0.1},
            {"file_name": "neg_test.jpg", "category_id": 1, "bbox": [10, 10, 20, -0.5], "score": 0.1},
        ]
        for idx, np_entry in enumerate(neg_preds):
            sub_d = self.test_dir / f"neg_pred_{idx}"
            f = create_synthetic_fixture(sub_d, images, [np_entry])
            out_d = sub_d / "out"
            with self.assertRaises(ValueError) as ctx:
                run_diagnosis(
                    dataset=f["dataset"],
                    predictions=f["predictions"],
                    summary=f["summary"],
                    output=str(out_d),
                    enforce_fixed_manifest=False,
                )
            self.assertIn("negative width or height", str(ctx.exception))
            self.assertFalse(out_d.exists())

        # Zero or negative dimensions in ground truth YOLO labels must NEVER be permitted
        gt_bad_cases = [
            [(0, 0.5, 0.5, 0.0, 0.2)],   # zero width GT
            [(0, 0.5, 0.5, 0.2, 0.0)],   # zero height GT
            [(0, 0.5, 0.5, -0.1, 0.2)],  # negative width GT
        ]
        valid_pred = [{"file_name": "bad_gt.jpg", "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9}]
        for idx, bad_labels in enumerate(gt_bad_cases):
            sub_d = self.test_dir / f"bad_gt_{idx}"
            bad_img = [{"id": 1, "file_name": "bad_gt.jpg", "width": 100, "height": 100, "labels": bad_labels}]
            f = create_synthetic_fixture(sub_d, bad_img, valid_pred)
            out_d = sub_d / "out"
            with self.assertRaises(ValueError):
                run_diagnosis(
                    dataset=f["dataset"],
                    predictions=f["predictions"],
                    summary=f["summary"],
                    output=str(out_d),
                    enforce_fixed_manifest=False,
                )
            self.assertFalse(out_d.exists())


class TestPinnedRevisionManifest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="test_pinned_val_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fixture = create_synthetic_fixture(
            self.root,
            [{"id": "a", "file_name": "a.jpg", "labels": [(0, .5, .5, .2, .2)]}],
            [],
        )
        self.manifest = Path(self.fixture["dataset"])
        self.digest = compute_sha256(self.manifest)

    def test_explicit_digest_matches_without_disabling_hash_validation(self):
        for strict in (False, True):
            with self.subTest(strict=strict):
                rows, actual = load_and_validate_manifest(
                    self.manifest, enforce_sha=strict, enforce_counts=False,
                    expected_manifest_sha256=self.digest,
                )
                self.assertEqual(len(rows), 1)
                self.assertEqual(actual, self.digest)
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    load_and_validate_manifest(
                        self.manifest, enforce_sha=strict, enforce_counts=False,
                        expected_manifest_sha256="0" * 64,
                    )

    def test_bad_digest_and_default_production_hash_are_rejected(self):
        for digest in (True, 123, "", "a" * 63, "A" * 64, "g" * 64):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                load_and_validate_manifest(
                    self.manifest, enforce_sha=False, enforce_counts=False,
                    expected_manifest_sha256=digest,
                )
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_and_validate_manifest(self.manifest)

    def test_explicit_digest_still_requires_production_split_counts(self):
        output = self.root / "output"
        with self.assertRaisesRegex(ValueError, "split count mismatch"):
            run_diagnosis(
                dataset=self.fixture["dataset"], predictions=self.fixture["predictions"],
                summary=self.fixture["summary"], output=str(output),
                enforce_fixed_manifest=False, expected_manifest_sha256=self.digest,
            )
        self.assertFalse(output.exists())

    def test_cli_rejects_digest_with_skip_before_scoring(self):
        with patch("scripts.summarize_v11_cached_predictions.run_diagnosis") as score:
            with self.assertRaises(SystemExit) as failure:
                main([
                    "--dataset", str(self.manifest), "--predictions", self.fixture["predictions"],
                    "--summary", self.fixture["summary"], "--output", str(self.root / "output"),
                    "--skip-manifest-hash-check", "--expected-manifest-sha256", self.digest,
                ])
            self.assertEqual(failure.exception.code, 2)
            score.assert_not_called()


if __name__ == "__main__":
    unittest.main()
