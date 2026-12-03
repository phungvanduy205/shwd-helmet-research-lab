#!/usr/bin/env python3
"""Calibrate validation detection operating point from Ultralytics predictions.

VAL calibration only (not independent Test). Detector-only evaluation,
not full robust serving or camera speed. Never activates automatically.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from PIL import Image

METADATA_SCOPE = (
    "VAL calibration, not independent Test, detector-only, "
    "NOT full robust serving or camera speed. Never activate automatically."
)
SELECTION_CRITERION = (
    "Select threshold maximizing minimum of four per-class P/R, "
    "prefer all four>=.93 then min rate then macro F1; unknown cannot pass."
)


def compute_iou(box1: Sequence[float], box2: Sequence[float]) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] bounding boxes."""
    b1_x1, b1_y1, b1_x2, b1_y2 = box1
    b2_x1, b2_y1, b2_x2, b2_y2 = box2

    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, b1_x2 - b1_x1) * max(0.0, b1_y2 - b1_y1)
    area2 = max(0.0, b2_x2 - b2_x1) * max(0.0, b2_y2 - b2_y1)

    union = area1 + area2 - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def match_scored_predictions(
    predictions: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[int, list[dict[str, Any]]]:
    """Greedily match scored predictions to ground truth boxes per image and class."""
    preds_by_img_cls: dict[tuple[Any, int], list[dict[str, Any]]] = {}
    for p in predictions:
        img_key = p.get("file_name", p.get("image_id", "__default__"))
        cid = int(p["classId"])
        preds_by_img_cls.setdefault((img_key, cid), []).append(p)

    gt_by_img_cls: dict[tuple[Any, int], list[dict[str, Any]]] = {}
    for g in ground_truth:
        img_key = g.get("file_name", g.get("image_id", "__default__"))
        cid = int(g["classId"])
        gt_by_img_cls.setdefault((img_key, cid), []).append(g)

    all_cids = {0, 1}
    for _, cid in preds_by_img_cls.keys():
        all_cids.add(cid)
    for _, cid in gt_by_img_cls.keys():
        all_cids.add(cid)

    perclass_rows: dict[int, list[dict[str, Any]]] = {cid: [] for cid in sorted(all_cids)}
    all_img_keys = {k[0] for k in preds_by_img_cls.keys()} | {k[0] for k in gt_by_img_cls.keys()}

    for img_key in sorted(all_img_keys, key=lambda x: str(x)):
        for cid in sorted(all_cids):
            img_preds = preds_by_img_cls.get((img_key, cid), [])
            img_gts = gt_by_img_cls.get((img_key, cid), [])

            sorted_preds = sorted(img_preds, key=lambda x: float(x["confidence"]), reverse=True)
            unused_gt_indices = set(range(len(img_gts)))

            for pred in sorted_preds:
                pbox = pred["box"]
                best_iou = -1.0
                best_gt_idx = -1
                for g_idx in unused_gt_indices:
                    iou = compute_iou(pbox, img_gts[g_idx]["box"])
                    if iou >= iou_threshold and iou > best_iou:
                        best_iou = iou
                        best_gt_idx = g_idx

                if best_gt_idx >= 0:
                    unused_gt_indices.remove(best_gt_idx)
                    matched = True
                else:
                    matched = False

                perclass_rows[cid].append({
                    "score": float(pred["confidence"]),
                    "matched": matched,
                    "classId": cid,
                })

    return perclass_rows


def aggregate_at_threshold(
    match_rows: dict[int, list[dict[str, Any]]] | Sequence[dict[str, Any]],
    gt_counts: dict[int, int],
    threshold: float,
) -> dict[str, Any]:
    """Compute per-class and micro aggregate metrics at the given confidence threshold."""
    if isinstance(match_rows, dict):
        grouped_rows: dict[int, list[dict[str, Any]]] = match_rows
    else:
        grouped_rows = {}
        for r in match_rows:
            grouped_rows.setdefault(int(r["classId"]), []).append(r)

    all_cids = {0, 1} | set(grouped_rows.keys()) | set(gt_counts.keys())
    sorted_cids = sorted(all_cids)

    classes_metric: dict[str, Any] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0

    four_rates: list[Optional[float]] = []

    for cid in sorted_cids:
        c_gt = int(gt_counts.get(cid, 0))
        c_rows = grouped_rows.get(cid, [])

        tp = sum(1 for r in c_rows if r["score"] >= threshold and r["matched"])
        fp = sum(1 for r in c_rows if r["score"] >= threshold and not r["matched"])
        fn = c_gt - tp

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_gt += c_gt

        prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
        rec = (tp / c_gt) if c_gt > 0 else None
        denom_f1 = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom_f1) if denom_f1 > 0 else None

        classes_metric[str(cid)] = {
            "class_id": cid,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "gt": c_gt,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

        if cid in (0, 1):
            four_rates.extend([prec, rec])

    micro_prec = (total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else None
    micro_rec = (total_tp / total_gt) if total_gt > 0 else None
    denom_f1_micro = 2 * total_tp + total_fp + total_fn
    micro_f1 = (2.0 * total_tp / denom_f1_micro) if denom_f1_micro > 0 else None

    micro_metric = {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "gt": total_gt,
        "precision": micro_prec,
        "recall": micro_rec,
        "f1": micro_f1,
    }

    f1_0 = classes_metric.get("0", {}).get("f1")
    f1_1 = classes_metric.get("1", {}).get("f1")
    if f1_0 is not None and f1_1 is not None:
        macro_f1: Optional[float] = (f1_0 + f1_1) / 2.0
    else:
        macro_f1 = None

    has_unknown = any(r is None for r in four_rates) or len(four_rates) < 4
    if has_unknown:
        min_rate: Optional[float] = None
        all_four_ge_93 = False
    else:
        valid_rates = [float(r) for r in four_rates if r is not None]
        min_rate = min(valid_rates)
        all_four_ge_93 = all(r >= 0.93 for r in valid_rates)

    return {
        "threshold": round(float(threshold), 4),
        "classes": classes_metric,
        "micro": micro_metric,
        "macro_f1": macro_f1,
        "min_rate": min_rate,
        "all_four_ge_93": all_four_ge_93,
        "has_unknown": has_unknown,
    }


def select_operating_point(curve: Sequence[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Select threshold maximizing min per-class P/R, preferring all four>=0.93 then min rate then macro F1."""
    eligible = [entry for entry in curve if not entry.get("has_unknown", True)]
    if not eligible:
        return None

    def _sort_key(entry: dict[str, Any]) -> tuple[int, float, float]:
        pref_93 = 1 if entry.get("all_four_ge_93", False) else 0
        min_r = float(entry["min_rate"]) if entry.get("min_rate") is not None else -1.0
        macro = float(entry["macro_f1"]) if entry.get("macro_f1") is not None else -1.0
        return (pref_93, min_r, macro)

    return max(eligible, key=_sort_key)


def compute_file_sha256(file_path: str) -> str:
    """Compute hex-encoded SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_manifest_and_ground_truth(dataset_dir: str) -> tuple[dict[str, tuple[int, int]], list[dict[str, Any]], int]:
    """Parse split_manifest.csv and validation labels into structured ground truth records."""
    dataset_root = str(Path(dataset_dir).resolve(strict=True))
    manifest_path = os.path.join(dataset_root, "reports", "split_manifest.csv")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Dataset split manifest not found: {manifest_path}")

    val_image_dims: dict[str, tuple[int, int]] = {}
    ground_truth: list[dict[str, Any]] = []
    seen_val_basenames: set[str] = set()
    val_count = 0

    with open(manifest_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"split", "output_image", "output_label"}.issubset(reader.fieldnames):
            raise ValueError("Manifest missing split/image/label columns")
        for row in reader:
            if row.get("split", "").strip() != "val":
                continue
            val_count += 1
            rel_img = row["output_image"].strip()
            rel_lbl = row["output_label"].strip()

            abs_img = str((Path(dataset_root) / rel_img).resolve())
            abs_lbl = str((Path(dataset_root) / rel_lbl).resolve())

            if os.path.commonpath([dataset_root, abs_img]) != dataset_root:
                raise ValueError(f"Path traversal detected in image path: {rel_img}")
            if os.path.commonpath([dataset_root, abs_lbl]) != dataset_root:
                raise ValueError(f"Path traversal detected in label path: {rel_lbl}")

            norm_img = os.path.normpath(os.path.relpath(abs_img, dataset_root))
            norm_lbl = os.path.normpath(os.path.relpath(abs_lbl, dataset_root))

            if os.path.dirname(norm_img) != os.path.normpath("images/val"):
                raise ValueError(f"Image not in exact images/val directory: {norm_img}")
            if os.path.dirname(norm_lbl) != os.path.normpath("labels/val"):
                raise ValueError(f"Label not in exact labels/val directory: {norm_lbl}")

            img_fname = os.path.basename(abs_img)
            lbl_fname = os.path.basename(abs_lbl)
            if img_fname in seen_val_basenames:
                raise ValueError(f"Duplicate val image filename: {img_fname}")
            seen_val_basenames.add(img_fname)

            if Path(img_fname).stem != Path(lbl_fname).stem:
                raise ValueError(f"Stem mismatch between {img_fname} and {lbl_fname}")

            if not os.path.isfile(abs_img):
                raise FileNotFoundError(f"Val image file does not exist: {abs_img}")
            if not os.path.isfile(abs_lbl):
                raise FileNotFoundError(f"Val label file does not exist: {abs_lbl}")

            with Image.open(abs_img) as img:
                w, h = img.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid image dimensions {w}x{h} for {abs_img}")
            val_image_dims[img_fname] = (w, h)

            if os.path.isfile(abs_lbl):
                with open(abs_lbl, "r", encoding="utf-8") as lf:
                    for line_no, line in enumerate(lf, start=1):
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if len(parts) != 5:
                            raise ValueError(f"Expected 5 fields in {abs_lbl}:{line_no}, got {len(parts)}")
                        if parts[0] not in ("0", "1"):
                            raise ValueError(f"Class must be integer 0 or 1 in {abs_lbl}:{line_no}: {parts[0]}")
                        cid = int(parts[0])
                        try:
                            coords = [float(p) for p in parts[1:5]]
                        except ValueError:
                            raise ValueError(f"Non-float coordinate in {abs_lbl}:{line_no}")
                        if not all(math.isfinite(c) for c in coords):
                            raise ValueError(f"Non-finite coordinate in {abs_lbl}:{line_no}")
                        cx, cy, bw, bh = coords
                        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 <= bw <= 1.0 and 0.0 <= bh <= 1.0):
                            raise ValueError(f"Coordinate out of normalized range [0, 1] in {abs_lbl}:{line_no}")
                        if (cx - bw / 2 < -1e-5 or cy - bh / 2 < -1e-5
                                or cx + bw / 2 > 1.00001 or cy + bh / 2 > 1.00001):
                            raise ValueError(f"Ground truth extends outside image in {abs_lbl}:{line_no}")

                        x1 = max(0.0, min(float(w), (cx - bw / 2.0) * w))
                        y1 = max(0.0, min(float(h), (cy - bh / 2.0) * h))
                        x2 = max(0.0, min(float(w), (cx + bw / 2.0) * w))
                        y2 = max(0.0, min(float(h), (cy + bh / 2.0) * h))
                        if x2 <= x1 or y2 <= y1:
                            raise ValueError(f"Degenerate ground truth box in {abs_lbl}:{line_no}")

                        ground_truth.append({
                            "file_name": img_fname,
                            "box": [x1, y1, x2, y2],
                            "classId": cid,
                        })

    if not val_count:
        raise ValueError("Manifest has no validation images")
    return val_image_dims, ground_truth, val_count


def load_and_validate_predictions(
    predictions_path: str,
    val_image_dims: dict[str, tuple[int, int]],
    category_id_base: int = 1,
) -> list[dict[str, Any]]:
    """Parse and strictly validate Ultralytics predictions JSON against val images."""
    if type(category_id_base) is not int or category_id_base not in (0, 1):
        raise ValueError("category_id_base must be explicitly 0 or 1")
    if not os.path.isfile(predictions_path):
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    with open(predictions_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError("Predictions JSON must be a list of records")

    valid_predictions: list[dict[str, Any]] = []
    for idx, r in enumerate(records):
        if not isinstance(r, dict):
            raise ValueError(f"Prediction record {idx} is not a dict")
        fname = r.get("file_name")
        if not isinstance(fname, str) or not fname:
            raise ValueError(f"Prediction record {idx} missing or invalid file_name")
        if fname not in val_image_dims:
            raise ValueError(f"Prediction record {idx} references unknown/non-val file_name: {fname}")

        cid = r.get("category_id")
        if type(cid) is not int or cid not in (category_id_base, category_id_base + 1):
            raise ValueError(f"Prediction record {idx} has category_id outside declared class mapping: {cid}")
        cid -= category_id_base

        score = r.get("score")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise ValueError(f"Prediction record {idx} score must be numeric")
        score = float(score)
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise ValueError(f"Prediction record {idx} score outside [0, 1] or non-finite: {score}")

        bbox = r.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f"Prediction record {idx} bbox must be 4-element list/tuple")
        try:
            coords = [float(v) for v in bbox]
        except (TypeError, ValueError):
            raise ValueError(f"Prediction record {idx} non-numeric bbox coords")
        if not all(math.isfinite(v) for v in coords):
            raise ValueError(f"Prediction record {idx} non-finite bbox coords")

        bx, by, bw, bh = coords
        if bw < 0.0 or bh < 0.0:
            raise ValueError(f"Prediction record {idx} has negative bbox size: {bbox}")

        w, h = val_image_dims[fname]
        x1 = max(0.0, min(float(w), bx))
        y1 = max(0.0, min(float(h), by))
        x2 = max(0.0, min(float(w), bx + bw))
        y2 = max(0.0, min(float(h), by + bh))

        # Ultralytics can export zero-area boxes after clipping/rounding. Keep
        # them as unmatched predictions, so they count as FP instead of vanishing.
        valid_predictions.append({
            "file_name": fname,
            "box": [x1, y1, x2, y2],
            "classId": cid,
            "confidence": score,
        })

    return valid_predictions


def calibrate(dataset_dir: str, predictions_path: str, output_path: str, category_id_base: int = 1) -> dict[str, Any]:
    """Execute complete validation operating point calibration and write atomic JSON."""
    if os.path.exists(output_path):
        raise FileExistsError(f"Output file already exists: {output_path}")

    val_image_dims, ground_truth, manifest_val_count = load_manifest_and_ground_truth(dataset_dir)
    predictions = load_and_validate_predictions(predictions_path, val_image_dims, category_id_base)

    gt_counts = {
        0: sum(1 for g in ground_truth if g["classId"] == 0),
        1: sum(1 for g in ground_truth if g["classId"] == 1),
    }

    match_rows = match_scored_predictions(predictions, ground_truth, iou_threshold=0.5)

    thresholds = [round(0.05 + 0.01 * i, 2) for i in range(76)]
    curve: list[dict[str, Any]] = [
        aggregate_at_threshold(match_rows, gt_counts, t) for t in thresholds
    ]

    selected = select_operating_point(curve)
    baseline_20 = aggregate_at_threshold(match_rows, gt_counts, 0.20)
    baseline_35 = aggregate_at_threshold(match_rows, gt_counts, 0.35)

    manifest_file = os.path.join(os.path.abspath(dataset_dir), "reports", "split_manifest.csv")
    payload = {
        "metadata": {
            "scope": METADATA_SCOPE,
            "selection_criterion": SELECTION_CRITERION,
            "matching_iou": 0.5,
            "prediction_category_id_base": category_id_base,
            "class_mapping": {str(category_id_base): "hat", str(category_id_base + 1): "person"},
            "manifest_val_count": manifest_val_count,
            "val_images_count": len(val_image_dims),
            "gt_counts": {str(k): v for k, v in gt_counts.items()},
            "input_sha256": {
                "split_manifest": compute_file_sha256(manifest_file),
                "predictions": compute_file_sha256(predictions_path),
            },
            "thresholds_evaluated": thresholds,
        },
        "selected": selected,
        "baselines": {
            "0.20": baseline_20,
            "0.35": baseline_35,
        },
        "curve": curve,
    }

    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{output_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    os.replace(tmp_path, output_path)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate validation detection operating point."
    )
    parser.add_argument("--dataset", required=True, help="Path to dataset directory.")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSON.")
    parser.add_argument("--output", required=True, help="Path to new output JSON.")
    parser.add_argument("--category-id-base", type=int, choices=(0, 1), default=1,
                        help="Ultralytics custom detection JSON uses 1,2; labels use 0,1.")
    args = parser.parse_args()

    payload = calibrate(args.dataset, args.predictions, args.output, args.category_id_base)
    sel = payload.get("selected")
    print("=== Validation Operating Point Calibration Summary ===")
    if sel is None:
        print("No valid operating point could pass selection criteria.")
    else:
        print(f"Selected Threshold : {sel['threshold']}")
        print(f"Goal Met (>= 0.93) : {sel['all_four_ge_93']}")
        print(f"Min Per-Class Rate : {sel['min_rate']}")
        print(f"Macro F1           : {sel['macro_f1']}")
        for cid, name in (("0", "hardhat"), ("1", "nonhardhat")):
            cm = sel["classes"].get(cid, {})
            print(
                f"  Class {cid} ({name:10s}): "
                f"P={cm.get('precision')} R={cm.get('recall')} F1={cm.get('f1')} "
                f"(TP={cm.get('tp')} FP={cm.get('fp')} FN={cm.get('fn')} GT={cm.get('gt')})"
            )
        mc = sel.get("micro", {})
        print(
            f"  Micro Aggregate     : "
            f"P={mc.get('precision')} R={mc.get('recall')} F1={mc.get('f1')}"
        )
    print(f"Output saved to    : {args.output}")


if __name__ == "__main__":
    main()
