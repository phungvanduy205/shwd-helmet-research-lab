"""
TRAIN-only hard-example selection helpers for object detection workflows.

Label-relative candidate error scoring and bounded example selection.
"""

import math
from typing import Any, Dict, List, Sequence


def _validate_box(box: Any) -> tuple:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"Box must be a 4-element sequence [x1, y1, x2, y2], got {box!r}.")
    for coord in box:
        if isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(coord):
            raise ValueError(f"Box coordinates must be finite numbers, got {coord!r}.")
    x1, y1, x2, y2 = box
    if x1 >= x2 or y1 >= y2:
        raise ValueError(
            f"Box must have proper positive area with x1 < x2 and y1 < y2, got [{x1}, {y1}, {x2}, {y2}]."
        )
    return float(x1), float(y1), float(x2), float(y2)


def _compute_iou(box_a: tuple, box_b: tuple) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection

    if union <= 0.0:
        return 0.0
    return intersection / union


def score_image(
    predictions: Sequence[Dict[str, Any]],
    ground_truth: Sequence[Dict[str, Any]],
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Score image predictions against ground truth labels.

    These metrics represent label-relative candidate errors indicating discrepancies
    between model predictions and reference labels, not manually established ground truth.
    """
    if isinstance(iou_threshold, bool) or not isinstance(iou_threshold, (int, float)) or not math.isfinite(iou_threshold):
        raise ValueError(f"iou_threshold must be a finite number, got {iou_threshold!r}.")
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be within [0, 1], got {iou_threshold!r}.")

    if isinstance(predictions, (str, bytes, dict)) or not hasattr(predictions, "__iter__"):
        raise ValueError("predictions must be an iterable sequence of dicts.")
    if isinstance(ground_truth, (str, bytes, dict)) or not hasattr(ground_truth, "__iter__"):
        raise ValueError("ground_truth must be an iterable sequence of dicts.")

    validated_preds = []
    for idx, pred in enumerate(predictions):
        if not isinstance(pred, dict):
            raise ValueError(f"Prediction item at index {idx} must be a dict.")
        if "class_id" not in pred or "box" not in pred or "confidence" not in pred:
            raise ValueError(f"Prediction item at index {idx} missing required keys ('class_id', 'box', 'confidence').")
        cid = pred["class_id"]
        if isinstance(cid, bool) or not isinstance(cid, int) or cid not in (0, 1):
            raise ValueError(f"Prediction class_id at index {idx} must be int exactly 0 or 1, got {cid!r}.")
        conf = pred["confidence"]
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
            raise ValueError(f"Prediction confidence at index {idx} must be finite in [0, 1], got {conf!r}.")
        box = _validate_box(pred["box"])
        validated_preds.append({"class_id": cid, "box": box, "confidence": float(conf)})

    validated_gt = []
    for idx, gt in enumerate(ground_truth):
        if not isinstance(gt, dict):
            raise ValueError(f"Ground truth item at index {idx} must be a dict.")
        if "class_id" not in gt or "box" not in gt:
            raise ValueError(f"Ground truth item at index {idx} missing required keys ('class_id', 'box').")
        cid = gt["class_id"]
        if isinstance(cid, bool) or not isinstance(cid, int) or cid not in (0, 1):
            raise ValueError(f"Ground truth class_id at index {idx} must be int exactly 0 or 1, got {cid!r}.")
        box = _validate_box(gt["box"])
        validated_gt.append({"class_id": cid, "box": box})

    same_class_candidates = []
    for p_idx, p in enumerate(validated_preds):
        for g_idx, g in enumerate(validated_gt):
            if p["class_id"] == g["class_id"]:
                iou = _compute_iou(p["box"], g["box"])
                if iou >= iou_threshold:
                    same_class_candidates.append((iou, p_idx, g_idx))

    same_class_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    matched_preds = set()
    matched_gts = set()
    for _, p_idx, g_idx in same_class_candidates:
        if p_idx not in matched_preds and g_idx not in matched_gts:
            matched_preds.add(p_idx)
            matched_gts.add(g_idx)

    missed_hat = sum(1 for g_idx, g in enumerate(validated_gt) if g["class_id"] == 0 and g_idx not in matched_gts)
    missed_head = sum(1 for g_idx, g in enumerate(validated_gt) if g["class_id"] == 1 and g_idx not in matched_gts)
    unmatched_class0_preds = [p_idx for p_idx, p in enumerate(validated_preds) if p["class_id"] == 0 and p_idx not in matched_preds]
    false_hat = len(unmatched_class0_preds)

    cross_candidates = []
    for p_idx in unmatched_class0_preds:
        for g_idx, g in enumerate(validated_gt):
            if g["class_id"] == 1:
                iou = _compute_iou(validated_preds[p_idx]["box"], g["box"])
                if iou >= 0.3:
                    cross_candidates.append((iou, p_idx, g_idx))

    cross_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    conflict_preds = set()
    conflict_gts = set()
    for _, p_idx, g_idx in cross_candidates:
        if p_idx not in conflict_preds and g_idx not in conflict_gts:
            conflict_preds.add(p_idx)
            conflict_gts.add(g_idx)

    conflicts = len(conflict_gts)
    score = 4.0 * conflicts + 2.0 * missed_hat + float(false_hat) + 0.25 * missed_head

    return {
        "conflicts": conflicts,
        "missed_hat": missed_hat,
        "missed_head": missed_head,
        "false_hat": false_hat,
        "score": score,
    }


def select_hard_examples(
    records: Sequence[Dict[str, Any]],
    limit: int = 384,
    max_per_group: int = 8,
) -> List[Dict[str, Any]]:
    """
    Select hard training examples bounded by score priority and group caps.

    This is an image-level bounded selector; not class balancing.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")
    if isinstance(max_per_group, bool) or not isinstance(max_per_group, int) or max_per_group <= 0:
        raise ValueError(f"max_per_group must be a positive integer, got {max_per_group!r}.")
    if isinstance(records, (str, bytes, dict)) or not hasattr(records, "__iter__"):
        raise ValueError("records must be an iterable sequence of record dicts.")

    record_list = list(records)
    required_numeric = ("conflicts", "missed_hat", "missed_head", "false_hat", "score")
    seen_ids = set()

    for idx, r in enumerate(record_list):
        if not isinstance(r, dict):
            raise ValueError(f"Record at index {idx} must be a dict.")

        if "id" not in r or not isinstance(r["id"], str) or len(r["id"]) == 0:
            raise ValueError(f"Record at index {idx} must contain a non-empty string 'id'.")
        rec_id = r["id"]
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate record id found: {rec_id!r}.")
        seen_ids.add(rec_id)

        if "group" not in r or not isinstance(r["group"], str) or len(r["group"]) == 0:
            raise ValueError(f"Record {rec_id!r} must contain a non-empty string 'group'.")

        if "split" not in r or r["split"] != "train":
            raise ValueError(f"Record {rec_id!r} has invalid split {r.get('split')!r}; only 'train' is allowed.")

        for field in required_numeric:
            if field not in r:
                raise ValueError(f"Record {rec_id!r} missing numeric field {field!r}.")
            val = r[field]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                raise ValueError(f"Record {rec_id!r} field {field!r} must be a non-negative finite number, got {val!r}.")

    ranked = sorted(record_list, key=lambda r: (-float(r["score"]), r["id"]))

    selected = []
    selected_ids = set()
    group_counts = {}
    priority_limit = min(math.ceil(0.6 * limit), limit)

    # Pass 1: prioritize records with conflicts > 0
    for r in ranked:
        if len(selected) >= priority_limit:
            break
        if r["conflicts"] > 0 and r["score"] > 0:
            grp = r["group"]
            if group_counts.get(grp, 0) < max_per_group:
                selected.append(r)
                selected_ids.add(r["id"])
                group_counts[grp] = group_counts.get(grp, 0) + 1

    # Pass 2: fill remaining slots from all score > 0 records
    for r in ranked:
        if len(selected) >= limit:
            break
        if r["id"] in selected_ids:
            continue
        if r["score"] <= 0:
            continue
        grp = r["group"]
        if group_counts.get(grp, 0) < max_per_group:
            selected.append(r)
            selected_ids.add(r["id"])
            group_counts[grp] = group_counts.get(grp, 0) + 1

    return selected
