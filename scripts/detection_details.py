"""Detection details, calibration, and COCO evaluation on cached YOLO predictions.

Consumes local cached predictions without inference and outputs details.json and calibration.json.
"""

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from PIL import Image
import numpy as np


def compute_sha256(file_path):
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def compute_iou(box1, box2):
    """Compute IoU between two boxes in [x, y, w, h] format."""
    x1_min, y1_min = box1[0], box1[1]
    x1_max, y1_max = box1[0] + box1[2], box1[1] + box1[3]

    x2_min, y2_min = box2[0], box2[1]
    x2_max, y2_max = box2[0] + box2[2], box2[1] + box2[3]

    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)

    inter_w = max(0.0, inter_xmax - inter_xmin)
    inter_h = max(0.0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union_area = area1 + area2 - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def atomic_write_json(file_path, data):
    """Atomically write JSON data to file with allow_nan=False."""
    tmp_path = str(file_path) + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, file_path)


def check_path_protection(dataset, predictions, output, calibration=None):
    """Validate path constraints and ancestor protection."""
    out_path = Path(output).resolve()
    if out_path.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    dataset_path = Path(dataset).resolve()
    pred_path = Path(predictions).resolve()

    if out_path == dataset_path or out_path == pred_path:
        raise ValueError(f"Output path cannot be identical to dataset or predictions path: {output}")

    try:
        dataset_path.relative_to(out_path)
        raise ValueError(f"Output path is an ancestor of dataset path: {output}")
    except ValueError as e:
        if "ancestor" in str(e):
            raise

    try:
        pred_path.relative_to(out_path)
        raise ValueError(f"Output path is an ancestor of predictions path: {output}")
    except ValueError as e:
        if "ancestor" in str(e):
            raise

    try:
        out_path.relative_to(dataset_path)
        raise ValueError(f"Output directory cannot be inside dataset directory: {output}")
    except ValueError as e:
        if "inside" in str(e):
            raise

    if calibration is not None:
        calib_path = Path(calibration).resolve()
        if out_path == calib_path:
            raise ValueError(f"Output path cannot be identical to calibration path: {output}")
        try:
            calib_path.relative_to(out_path)
            raise ValueError(f"Output path is an ancestor of calibration path: {output}")
        except ValueError as e:
            if "ancestor" in str(e):
                raise


def load_dataset_gt(dataset_root, split):
    """Load images and YOLO ground truth annotations."""
    img_dir = os.path.join(dataset_root, "images", split)
    label_dir = os.path.join(dataset_root, "labels", split)

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image directory not found: {img_dir}")
    if not os.path.isdir(label_dir):
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    raw_files = [f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in valid_extensions]
    if not raw_files:
        raise ValueError(f"No image files found in {img_dir}")

    # Check duplicate filenames
    seen_lower = set()
    for f in raw_files:
        low = f.lower()
        if low in seen_lower:
            raise ValueError(f"Duplicate image filename detected: {f}")
        seen_lower.add(low)

    sorted_image_files = sorted(raw_files)

    images_info = []  # list of (image_id, file_name, width, height)
    image_name_to_id = {}
    id_to_dims = {}

    for idx, fname in enumerate(sorted_image_files, start=1):
        if os.path.basename(fname) != fname or "/" in fname or "\\" in fname or ".." in fname:
            raise ValueError(f"Path traversal detected in image filename: {fname}")
        img_path = os.path.join(img_dir, fname)
        with Image.open(img_path) as img:
            w, h = img.size
        if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
            raise ValueError(f"Invalid image dimensions for {fname}: width={w}, height={h}")
        images_info.append((idx, fname, w, h))
        image_name_to_id[fname] = idx
        id_to_dims[idx] = (w, h)

    # Read YOLO labels
    annotations = []  # list of dicts: id, image_id, category_id, bbox [x,y,w,h], area
    ann_id = 1

    for img_id, fname, w, h in images_info:
        stem = os.path.splitext(fname)[0]
        label_path = os.path.join(label_dir, f"{stem}.txt")
        if not os.path.isfile(label_path):
            continue

        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line_num, line in enumerate(lines, start=1):
            line_str = line.strip()
            if not line_str:
                continue
            parts = line_str.split()
            if len(parts) != 5:
                raise ValueError(
                    f"Malformed YOLO label in {label_path}:{line_num}: expected 5 parts, got {len(parts)}"
                )

            cls_str, xc_str, yc_str, bw_str, bh_str = parts
            if cls_str not in ("0", "1"):
                raise ValueError(
                    f"Invalid YOLO class '{cls_str}' in {label_path}:{line_num}: must be strict int 0 or 1"
                )
            cls_int = int(cls_str)
            cat_id = cls_int + 1  # 0 -> 1 (hat), 1 -> 2 (person)

            try:
                xc = float(xc_str)
                yc = float(yc_str)
                bw = float(bw_str)
                bh = float(bh_str)
            except ValueError:
                raise ValueError(f"Non-numeric coordinate in {label_path}:{line_num}")

            if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(bw) and math.isfinite(bh)):
                raise ValueError(f"Non-finite coordinate in {label_path}:{line_num}")

            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                raise ValueError(
                    f"Normalized coordinates out of bounds [0, 1] in {label_path}:{line_num}: {parts}"
                )

            # Box in original pixels
            box_w = bw * float(w)
            box_h = bh * float(h)
            box_x = (xc - bw / 2.0) * float(w)
            box_y = (yc - bh / 2.0) * float(h)
            box_area = box_w * box_h
            if box_x < -1e-3 or box_y < -1e-3 or box_x + box_w > w + 1e-3 or box_y + box_h > h + 1e-3:
                raise ValueError(f"Ground truth box extends beyond image: {label_path}:{line_num}")

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": [box_x, box_y, box_w, box_h],
                "area": box_area,
                "iscrowd": 0
            })
            ann_id += 1

    return images_info, image_name_to_id, id_to_dims, annotations


def load_and_validate_predictions(predictions_path, image_name_to_id, id_to_dims):
    """Load and strictly validate cached Ultralytics predictions."""
    if not os.path.isfile(predictions_path):
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    with open(predictions_path, "r", encoding="utf-8") as f:
        try:
            preds_raw = json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to parse predictions JSON: {e}")

    if not isinstance(preds_raw, list):
        raise ValueError("Predictions file must contain a JSON list")

    validated_preds = []
    dropped_clipped_count = 0

    for i, p in enumerate(preds_raw):
        if not isinstance(p, dict):
            raise ValueError(f"Prediction entry {i} is not a dict")

        fname = p.get("file_name")
        if not isinstance(fname, str):
            raise ValueError(f"Prediction entry {i} missing valid 'file_name'")

        if os.path.basename(fname) != fname or "/" in fname or "\\" in fname or ".." in fname:
            raise ValueError(
                f"Prediction entry {i} file_name must be an exact basename without path separators: {fname}"
            )

        if fname not in image_name_to_id:
            raise ValueError(f"Prediction entry {i} references unknown file_name: {fname}")

        img_id = image_name_to_id[fname]
        img_w, img_h = id_to_dims[img_id]

        cat_id = p.get("category_id")
        if isinstance(cat_id, bool) or not isinstance(cat_id, int) or cat_id not in (1, 2):
            raise ValueError(
                f"Prediction entry {i} has invalid category_id: {cat_id}, must be strict int 1 or 2"
            )

        score = p.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"Prediction entry {i} has non-finite score: {score}")
        score = float(score)
        if score < 0.0 or score > 1.0:
            raise ValueError(f"Prediction entry {i} score {score} out of bounds [0, 1]")

        bbox = p.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f"Prediction entry {i} bbox must be list/tuple of 4 numbers, got {bbox}")

        for val in bbox:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Prediction entry {i} bbox contains non-finite value: {bbox}")

        x, y, bw, bh = [float(v) for v in bbox]
        if bw < 0.0 or bh < 0.0:
            raise ValueError(f"Prediction entry {i} bbox has negative width or height: {bbox}")

        # Clamp prediction box to original image bounds [0, img_w], [0, img_h]
        x1 = max(0.0, min(float(img_w), x))
        y1 = max(0.0, min(float(img_h), y))
        x2 = max(0.0, min(float(img_w), x + bw))
        y2 = max(0.0, min(float(img_h), y + bh))
        clamped_w = max(0.0, x2 - x1)
        clamped_h = max(0.0, y2 - y1)

        if clamped_w <= 0.0 or clamped_h <= 0.0 or (clamped_w * clamped_h) <= 0.0:
            dropped_clipped_count += 1
            continue

        validated_preds.append({
            "image_id": img_id,
            "file_name": fname,
            "category_id": cat_id,
            "score": score,
            "bbox": [x1, y1, clamped_w, clamped_h],
            "area": clamped_w * clamped_h
        })

    return validated_preds, dropped_clipped_count


def run_pycocotools_eval(images_info, annotations, predictions):
    """Run pycocotools COCOeval with maxDets=[1, 10, 300] and extract precision tensor."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as e:
        raise ImportError(f"pycocotools is required for COCO evaluation: {e}")

    gt_dict = {
        "images": [{"id": img_id, "file_name": fname, "width": w, "height": h} for img_id, fname, w, h in images_info],
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "hat"},
            {"id": 2, "name": "person"}
        ]
    }

    coco_gt = COCO()
    coco_gt.dataset = gt_dict
    with open(os.devnull, "w") as fnull:
        with contextlib.redirect_stdout(fnull):
            coco_gt.createIndex()

    coco_dt_list = [
        {
            "image_id": p["image_id"],
            "category_id": p["category_id"],
            "bbox": p["bbox"],
            "score": p["score"]
        }
        for p in predictions
    ]

    if len(coco_dt_list) == 0:
        coco_dt = COCO()
        coco_dt.dataset = {
            "images": list(coco_gt.dataset["images"]),
            "categories": copy.deepcopy(coco_gt.dataset["categories"]),
            "annotations": []
        }
        with open(os.devnull, "w") as fnull:
            with contextlib.redirect_stdout(fnull):
                coco_dt.createIndex()
    else:
        with open(os.devnull, "w") as fnull:
            with contextlib.redirect_stdout(fnull):
                coco_dt = coco_gt.loadRes(coco_dt_list)

    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.params.maxDets = [1, 10, 300]

    with open(os.devnull, "w") as fnull:
        with contextlib.redirect_stdout(fnull):
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()

    prec = coco_eval.eval["precision"]
    # Dimensions: [T, R, K, A, M]
    aind_small = coco_eval.params.areaRngLbl.index("small")
    mind_300 = coco_eval.params.maxDets.index(300)
    aind_all = coco_eval.params.areaRngLbl.index("all")

    # AP_S at small / all categories / maxDet300
    prec_small = prec[:, :, :, aind_small, mind_300]
    valid_s = prec_small[prec_small > -1]
    ap_s = float(np.mean(valid_s)) if len(valid_s) > 0 else None

    # Overall AP50_95 and AP50
    prec_all = prec[:, :, :, aind_all, mind_300]
    valid_all = prec_all[prec_all > -1]
    overall_ap50_95 = float(np.mean(valid_all)) if len(valid_all) > 0 else None

    prec_50 = prec[0, :, :, aind_all, mind_300]
    valid_50 = prec_50[prec_50 > -1]
    overall_ap50 = float(np.mean(valid_50)) if len(valid_50) > 0 else None

    cat_map = {1: "hat", 2: "person"}
    per_class = {}
    for k_idx, cat_id in enumerate(coco_eval.params.catIds):
        name = cat_map.get(cat_id, str(cat_id))
        prec_cat = prec[:, :, k_idx, aind_all, mind_300]
        v_cat = prec_cat[prec_cat > -1]
        ap_k = float(np.mean(v_cat)) if len(v_cat) > 0 else None

        prec_cat_50 = prec[0, :, k_idx, aind_all, mind_300]
        v_cat_50 = prec_cat_50[prec_cat_50 > -1]
        ap50_k = float(np.mean(v_cat_50)) if len(v_cat_50) > 0 else None

        per_class[name] = {
            "ap50": ap50_k,
            "ap50_95": ap_k,
            "AP50": ap50_k,
            "AP5095": ap_k
        }

    stats_list = [float(s) if s >= 0 else None for s in coco_eval.stats] if coco_eval.stats is not None else []

    return {
        "ap_s": ap_s,
        "overall_ap50": overall_ap50,
        "overall_ap50_95": overall_ap50_95,
        "per_class": per_class,
        "stats": stats_list
    }


def evaluate_threshold_class_aware(predictions, annotations, conf_thresh):
    """Class-aware one-to-one greedy greatest IoU >= 0.5 matching at a confidence threshold."""
    filtered_preds = [p for p in predictions if p["score"] >= conf_thresh]
    sorted_preds = sorted(filtered_preds, key=lambda p: p["score"], reverse=True)

    gt_by_img_cat = {}
    for ann in annotations:
        key = (ann["image_id"], ann["category_id"])
        gt_by_img_cat.setdefault(key, []).append(ann)

    preds_by_img_cat = {}
    for p in sorted_preds:
        key = (p["image_id"], p["category_id"])
        preds_by_img_cat.setdefault(key, []).append(p)

    all_img_ids = {ann["image_id"] for ann in annotations} | {p["image_id"] for p in predictions}

    class_counts = {
        1: {"tp": 0, "fp": 0, "fn": 0, "gt": 0},
        2: {"tp": 0, "fp": 0, "fn": 0, "gt": 0}
    }

    for ann in annotations:
        class_counts[ann["category_id"]]["gt"] += 1

    for cat_id in (1, 2):
        for img_id in all_img_ids:
            gts = gt_by_img_cat.get((img_id, cat_id), [])
            preds = preds_by_img_cat.get((img_id, cat_id), [])
            matched_gts = set()

            for pred in preds:
                best_iou = -1.0
                best_gt_idx = -1
                for gt_idx, gt in enumerate(gts):
                    if gt_idx in matched_gts:
                        continue
                    iou = compute_iou(pred["bbox"], gt["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx

                if best_iou >= 0.5:
                    matched_gts.add(best_gt_idx)
                    class_counts[cat_id]["tp"] += 1
                else:
                    class_counts[cat_id]["fp"] += 1

            unmatched_gts = len(gts) - len(matched_gts)
            class_counts[cat_id]["fn"] += unmatched_gts

    results = {}
    valid_p = []
    valid_r = []
    valid_f1 = []

    cat_map = {1: "hat", 2: "person"}
    for cat_id in (1, 2):
        name = cat_map[cat_id]
        tp = class_counts[cat_id]["tp"]
        fp = class_counts[cat_id]["fp"]
        fn = class_counts[cat_id]["fn"]
        gt_tot = class_counts[cat_id]["gt"]

        if gt_tot == 0:
            precision = None
            recall = None
            f1 = None
        else:
            if (tp + fp) == 0:
                precision = 0.0
                recall = 0.0
                f1 = 0.0
            else:
                precision = float(tp / (tp + fp))
                recall = float(tp / gt_tot)
                if (precision + recall) > 0.0:
                    f1 = float(2.0 * precision * recall / (precision + recall))
                else:
                    f1 = 0.0

        results[name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
        if precision is not None:
            valid_p.append(precision)
        if recall is not None:
            valid_r.append(recall)
        if f1 is not None:
            valid_f1.append(f1)

    macro_p = float(np.mean(valid_p)) if valid_p else None
    macro_r = float(np.mean(valid_r)) if valid_r else None
    macro_f1 = float(np.mean(valid_f1)) if valid_f1 else None

    return results, macro_p, macro_r, macro_f1


def compute_calibration_val(predictions, annotations, weights_sha256):
    """Perform confidence sweep calibration on validation split."""
    thresholds_to_sweep = sorted(list(set([round(i * 0.05, 2) for i in range(1, 20)] + [0.35])))

    threshold_results = []
    for conf in thresholds_to_sweep:
        per_class, macro_p, macro_r, macro_f1 = evaluate_threshold_class_aware(predictions, annotations, conf)

        p_hat = per_class["hat"]["precision"]
        r_hat = per_class["hat"]["recall"]
        p_person = per_class["person"]["precision"]
        r_person = per_class["person"]["recall"]

        if p_hat is not None and r_hat is not None and p_person is not None and r_person is not None:
            targets_met = bool(
                p_hat >= 0.90 and r_hat >= 0.90 and p_person >= 0.90 and r_person >= 0.95
            )
            r1 = p_hat / 0.90
            r2 = r_hat / 0.90
            r3 = p_person / 0.90
            r4 = r_person / 0.95
            min_target_norm = float(min(r1, r2, r3, r4))
        else:
            targets_met = False
            min_target_norm = 0.0

        threshold_results.append({
            "confidence": conf,
            "perClass": per_class,
            "macroPrecision": macro_p,
            "macroRecall": macro_r,
            "meanF1": macro_f1,
            "targetsMet": targets_met,
            "minTargetNormalized": min_target_norm
        })

    eligible = [t for t in threshold_results if t["targetsMet"]]
    if eligible:
        eligible.sort(
            key=lambda t: (t["meanF1"] if t["meanF1"] is not None else -1.0, t["confidence"]),
            reverse=True
        )
        selected_confidence = eligible[0]["confidence"]
        diagnostic_confidence = eligible[0]["confidence"]
        overall_targets_met = True
        selection_basis = "targets_met_max_mean_f1"
    else:
        selected_confidence = None
        overall_targets_met = False
        diagnostic_sorted = sorted(
            threshold_results,
            key=lambda t: (
                t["minTargetNormalized"],
                t["meanF1"] if t["meanF1"] is not None else -1.0,
                t["confidence"]
            ),
            reverse=True
        )
        diagnostic_confidence = diagnostic_sorted[0]["confidence"]
        selection_basis = "unmet_diagnostic_max_min_target_normalized"

    calibration_data = {
        "version": 1,
        "split": "val",
        "weightsSha256": weights_sha256.lower(),
        "selectedConfidence": selected_confidence,
        "diagnosticConfidence": diagnostic_confidence,
        "targetsMet": overall_targets_met,
        "selectionBasis": selection_basis,
        "frozen": True,
        "thresholds": threshold_results
    }
    return calibration_data


def compute_class_agnostic_confusion(predictions, annotations, conf_thresh):
    """Compute 3x3 class-agnostic confusion matrix at operating point confidence."""
    filtered_preds = [p for p in predictions if p["score"] >= conf_thresh]
    sorted_preds = sorted(filtered_preds, key=lambda p: p["score"], reverse=True)

    gt_by_img = {}
    for ann in annotations:
        gt_by_img.setdefault(ann["image_id"], []).append(ann)

    preds_by_img = {}
    for p in sorted_preds:
        preds_by_img.setdefault(p["image_id"], []).append(p)

    all_img_ids = {ann["image_id"] for ann in annotations} | {p["image_id"] for p in predictions}

    # Rows: predicted (0: hat, 1: person, 2: background)
    # Cols: true (0: hat, 1: person, 2: background)
    counts = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]

    for img_id in all_img_ids:
        img_gts = gt_by_img.get(img_id, [])
        img_preds = preds_by_img.get(img_id, [])
        matched_gt_indices = set()

        for pred in img_preds:
            pred_row = 0 if pred["category_id"] == 1 else 1
            best_iou = -1.0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(img_gts):
                if gt_idx in matched_gt_indices:
                    continue
                iou = compute_iou(pred["bbox"], gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= 0.5:
                matched_gt_indices.add(best_gt_idx)
                gt_cat = img_gts[best_gt_idx]["category_id"]
                gt_col = 0 if gt_cat == 1 else 1
                counts[pred_row][gt_col] += 1
            else:
                # Leftover pred -> background column
                counts[pred_row][2] += 1

        for gt_idx, gt in enumerate(img_gts):
            if gt_idx not in matched_gt_indices:
                gt_col = 0 if gt["category_id"] == 1 else 1
                # Leftover GT -> background row
                counts[2][gt_col] += 1

    counts[2][2] = 0  # No ground truth background true negatives
    return counts


def analyze(dataset, predictions, split, output, weights_sha256, calibration=None):
    """Analyze predictions, compute metrics, and write atomic details and calibration JSONs."""
    # CLI finite & string validation
    if not isinstance(split, str) or split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got: {split}")

    if (
        not isinstance(weights_sha256, str)
        or len(weights_sha256) != 64
        or not all(c in "0123456789abcdefABCDEF" for c in weights_sha256)
    ):
        raise ValueError(f"weights_sha256 must be a 64-hex string, got: {weights_sha256}")

    weights_sha256 = weights_sha256.lower()

    # Path protection checks
    check_path_protection(dataset, predictions, output, calibration)

    # Hash of predictions file
    predictions_sha256 = compute_sha256(predictions)

    # Load dataset GT
    images_info, image_name_to_id, id_to_dims, annotations = load_dataset_gt(dataset, split)

    # Load and validate predictions
    validated_preds, dropped_clipped_count = load_and_validate_predictions(
        predictions, image_name_to_id, id_to_dims
    )

    # Run pycocotools COCO evaluation
    coco_metrics = run_pycocotools_eval(images_info, annotations, validated_preds)

    # Small objects support counts and boundaries
    support_strict = sum(1 for ann in annotations if ann["area"] < 1024.0)
    support_inclusive = sum(1 for ann in annotations if ann["area"] <= 1024.0)

    small_objects_dict = {
        "ap": coco_metrics["ap_s"],
        "method": "COCOeval bbox AP@[.50:.95], maxDets=300, original image area <=32^2",
        "support": support_inclusive,
        "supportStrict": support_strict,
        "supportCocoInclusive": support_inclusive,
        "boundaries": {
            "min": 0,
            "max": 1024,
            "strictLessThan": 1024,
            "cocoInclusive": True,
            "description": "original image area < 32^2 (COCO implementation is area <= 32^2)"
        }
    }

    # Calibration logic
    calibration_to_write = None
    if split == "val":
        calibration_data = compute_calibration_val(validated_preds, annotations, weights_sha256)
        calibration_to_write = calibration_data

        if calibration is not None:
            if not os.path.isfile(calibration):
                raise FileNotFoundError(f"Provided calibration file not found: {calibration}")
            with open(calibration, "r", encoding="utf-8") as f:
                c_json = json.load(f)
            if c_json.get("split") != "val":
                raise ValueError("Validation calibration must have split 'val'")
            if c_json.get("weightsSha256", "").lower() != weights_sha256:
                raise ValueError("Validation calibration weightsSha256 does not match weights-sha256")

        if calibration_data["selectedConfidence"] is not None:
            operating_conf = float(calibration_data["selectedConfidence"])
            operating_source = "validation_calibrated"
            operating_targets_met = True
        else:
            operating_conf = float(calibration_data["diagnosticConfidence"])
            operating_source = "diagnostic_unmet"
            operating_targets_met = False
    else:  # split == "test"
        if calibration is not None:
            if not os.path.isfile(calibration):
                raise FileNotFoundError(f"Calibration file not found: {calibration}")
            with open(calibration, "r", encoding="utf-8") as f:
                try:
                    calib_dict = json.load(f)
                except Exception as e:
                    raise ValueError(f"Failed to parse calibration JSON: {e}")

            if not isinstance(calib_dict, dict):
                raise ValueError("Calibration file must contain a JSON object")
            if calib_dict.get("split") != "val":
                raise ValueError(f"Calibration split must be 'val', got: {calib_dict.get('split')}")
            if calib_dict.get("frozen") is not True:
                raise ValueError("Calibration must have frozen=True")
            calib_weights = str(calib_dict.get("weightsSha256", "")).lower()
            if calib_weights != weights_sha256:
                raise ValueError(
                    f"Calibration weights SHA256 ({calib_weights}) does not match model weights SHA256 ({weights_sha256})"
                )

            sel_conf = calib_dict.get("selectedConfidence")
            targets_met = calib_dict.get("targetsMet") is True
            for value in (sel_conf, calib_dict.get("diagnosticConfidence")):
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1):
                    raise ValueError("Calibration confidence must be a finite rate")
            if targets_met and sel_conf is None:
                raise ValueError("Calibration cannot meet targets without selected confidence")

            if sel_conf is not None and targets_met:
                operating_conf = float(sel_conf)
                operating_source = "validation_calibrated"
                operating_targets_met = True
            else:
                diag_conf = calib_dict.get("diagnosticConfidence")
                if diag_conf is None or not math.isfinite(float(diag_conf)):
                    raise ValueError("Calibration missing valid diagnosticConfidence")
                operating_conf = float(diag_conf)
                operating_source = "diagnostic_unmet"
                operating_targets_met = False
        else:
            operating_conf = 0.35
            operating_source = "default_not_validation_selected"
            operating_targets_met = False

    # Compute fixed metrics at operating point
    per_class_fixed, macro_p, macro_r, macro_f1 = evaluate_threshold_class_aware(
        validated_preds, annotations, operating_conf
    )

    fixed_metrics_dict = {
        "perClass": per_class_fixed,
        "macroPrecision": macro_p,
        "macroRecall": macro_r,
        "macroF1": macro_f1
    }

    # Compute 3x3 confusion matrix at operating point
    confusion_counts = compute_class_agnostic_confusion(
        validated_preds, annotations, operating_conf
    )

    confusion_dict = {
        "labels": ["hat", "person", "background"],
        "axes": {
            "rows": "predicted",
            "columns": "true"
        },
        "confidence": operating_conf,
        "matchingIoU": 0.5,
        "counts": confusion_counts
    }

    # GT counts
    hat_gt_count = sum(1 for ann in annotations if ann["category_id"] == 1)
    person_gt_count = sum(1 for ann in annotations if ann["category_id"] == 2)
    gt_counts_dict = {
        "hat": hat_gt_count,
        "person": person_gt_count,
        "total": hat_gt_count + person_gt_count
    }

    # Build details.json
    details_data = {
        "version": 1,
        "split": split,
        "weightsSha256": weights_sha256,
        "predictionsSha256": predictions_sha256,
        "smallObjects": small_objects_dict,
        "coco": {
            "ap50": coco_metrics["overall_ap50"],
            "ap50_95": coco_metrics["overall_ap50_95"],
            "AP50": coco_metrics["overall_ap50"],
            "AP5095": coco_metrics["overall_ap50_95"],
            "perClass": coco_metrics["per_class"],
            "stats": coco_metrics["stats"]
        },
        "operatingPoint": {
            "confidence": operating_conf,
            "source": operating_source,
            "targetsMet": operating_targets_met
        },
        "fixedMetrics": fixed_metrics_dict,
        "confusion": confusion_dict,
        "groundTruthCounts": gt_counts_dict,
        "images": len(images_info),
        "droppedClippedPredictions": dropped_clipped_count
    }

    # Create output directory
    os.makedirs(output, exist_ok=False)

    # Write files atomically
    details_path = os.path.join(output, "details.json")
    atomic_write_json(details_path, details_data)

    if calibration_to_write is not None:
        calibration_path = os.path.join(output, "calibration.json")
        atomic_write_json(calibration_path, calibration_to_write)

    return details_data


def main():
    parser = argparse.ArgumentParser(description="Detailed evaluation and calibration of YOLO predictions.")
    parser.add_argument("--dataset", required=True, type=str, help="Path to YOLO root dataset directory")
    parser.add_argument("--predictions", required=True, type=str, help="Path to Ultralytics JSON predictions")
    parser.add_argument("--split", required=True, choices=["val", "test"], help="Dataset split (val or test)")
    parser.add_argument("--output", required=True, type=str, help="Path to new nonexistent output directory")
    parser.add_argument(
        "--weights-sha256",
        dest="weights_sha256",
        required=True,
        type=str,
        help="64-character hex SHA-256 hash of model weights"
    )
    parser.add_argument(
        "--calibration",
        required=False,
        default=None,
        type=str,
        help="Optional validation-derived calibration JSON file"
    )
    args = parser.parse_args()

    analyze(
        dataset=args.dataset,
        predictions=args.predictions,
        split=args.split,
        output=args.output,
        weights_sha256=args.weights_sha256,
        calibration=args.calibration
    )


if __name__ == "__main__":
    main()
