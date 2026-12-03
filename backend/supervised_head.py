"""Supervised binary head-crop classifier using CLIP ViT-B/32 encoder.

Class 0: construction hardhat worn on head.
Class 1: head without construction hardhat (cloth caps, helmets, hair, etc.).
Offline research only; does not recover missing head proposals from detector.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from backend.helmet_verifier import (
        EXPECTED_CLIP_SHA256,
        EXPECTED_CLIP_SIZE,
        _get_clip_module,
        stream_sha256,
        validate_config,
    )
except ImportError:
    from helmet_verifier import (  # type: ignore
        EXPECTED_CLIP_SHA256,
        EXPECTED_CLIP_SIZE,
        _get_clip_module,
        stream_sha256,
        validate_config,
    )

FEATURE_DIM = 512
DEFAULT_CROP_EXPANSION = 0.12
DEFAULT_MIN_SIDE = 16
TARGET_CLASSES = {0: "hardhat", 1: "nonhardhat"}


def sanitize_box(
    box: Sequence[float],
    img_w: int,
    img_h: int,
    min_side: int = DEFAULT_MIN_SIDE,
    crop_expansion: float = DEFAULT_CROP_EXPANSION,
) -> tuple[int, int, int, int] | None:
    """Sanitize and expand box crop coordinates strictly within image boundaries.

    Returns (crop_x1, crop_y1, crop_x2, crop_y2) as pixel integers or None if invalid.
    """
    if img_w <= 0 or img_h <= 0:
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None

    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if x2 <= x1 or y2 <= y1:
        return None

    c_x1 = max(0.0, min(float(img_w), x1))
    c_y1 = max(0.0, min(float(img_h), y1))
    c_x2 = max(0.0, min(float(img_w), x2))
    c_y2 = max(0.0, min(float(img_h), y2))

    orig_w = c_x2 - c_x1
    orig_h = c_y2 - c_y1
    if orig_w < min_side or orig_h < min_side:
        return None

    exp_w = crop_expansion * orig_w
    exp_h = crop_expansion * orig_h

    crop_x1 = max(0, int(math.floor(c_x1 - exp_w)))
    crop_y1 = max(0, int(math.floor(c_y1 - exp_h)))
    crop_x2 = min(img_w, int(math.ceil(c_x2 + exp_w)))
    crop_y2 = min(img_h, int(math.ceil(c_y2 + exp_h)))

    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return None

    return (crop_x1, crop_y1, crop_x2, crop_y2)


def yolo_to_xyxy(
    xc: float,
    yc: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float] | None:
    """Convert normalized YOLO center-w-h to pixel coordinates [x1, y1, x2, y2]."""
    for v in (xc, yc, w, h):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
    if w <= 0.0 or h <= 0.0 or img_w <= 0 or img_h <= 0:
        return None
    half_w = (float(w) * img_w) / 2.0
    half_h = (float(h) * img_h) / 2.0
    cx = float(xc) * img_w
    cy = float(yc) * img_h
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def sample_image_crops(
    candidates: Sequence[dict[str, Any]],
    img_w: int,
    img_h: int,
    max_per_class: int = 2,
    min_side: int = DEFAULT_MIN_SIDE,
    crop_expansion: float = DEFAULT_CROP_EXPANSION,
) -> list[dict[str, Any]]:
    """Deterministically filter and sample at most max_per_class crops per class for an image."""
    by_class: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for cand in candidates:
        cid = cand.get("class_id")
        if cid not in (0, 1):
            continue
        raw_box = cand.get("box")
        crop_box = sanitize_box(
            raw_box, img_w, img_h, min_side=min_side, crop_expansion=crop_expansion
        )
        if crop_box is None:
            continue
        x1, y1, x2, y2 = raw_box
        area = (x2 - x1) * (y2 - y1)
        item = dict(cand)
        item["crop_box"] = crop_box
        item["area"] = area
        by_class[cid].append(item)

    selected: list[dict[str, Any]] = []
    for cid in (0, 1):
        by_class[cid].sort(key=lambda x: (-x["area"], x.get("line_idx", 0)))
        selected.extend(by_class[cid][:max_per_class])

    selected.sort(key=lambda x: (x.get("line_idx", 0), x["class_id"]))
    return selected


def compute_binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, Any]:
    """Compute binary classification metrics for 0=hardhat, 1=nonhardhat.

    TP: true=0, pred=0 (correct hardhat)
    FP: true=1, pred=0 (nonhardhat false acceptance)
    TN: true=1, pred=1 (correct nonhardhat rejection)
    FN: true=0, pred=1 (hardhat false rejection)

    Undefined ratios yield None rather than fake 0.0.
    """
    if not isinstance(y_true, (list, tuple)):
        y_true = list(y_true)
    if not isinstance(y_pred, (list, tuple)):
        y_pred = list(y_pred)

    if len(y_true) == 0:
        raise ValueError("Cannot compute binary metrics on empty labels")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_true)} vs len(y_pred)={len(y_pred)}"
        )

    for idx, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if isinstance(yt, bool) or yt not in (0, 1):
            raise ValueError(f"Malformed label in y_true at index {idx}: {yt!r} (must be 0 or 1)")
        if isinstance(yp, bool) or yp not in (0, 1):
            raise ValueError(f"Malformed prediction in y_pred at index {idx}: {yp!r} (must be 0 or 1)")

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    total = len(y_true)

    hardhat_recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    hardhat_precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    nonhardhat_recall = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    nonhardhat_far = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    accuracy = float((tp + tn) / total) if total > 0 else None
    denom = 2 * tp + fp + fn
    f1 = float((2 * tp) / denom) if denom > 0 and (tp + fn) > 0 else None

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total": total,
        "hardhat_recall": hardhat_recall,
        "hardhat_precision": hardhat_precision,
        "nonhardhat_recall": nonhardhat_recall,
        "nonhardhat_far": nonhardhat_far,
        "accuracy": accuracy,
        "f1": f1,
    }


def select_val_threshold(
    probs: Sequence[float],
    labels: Sequence[int],
    target_recall: float = 0.95,
    num_grid_steps: int = 200,
) -> dict[str, Any]:
    """Select decision threshold strictly on validation set.

    Minimizes nonhardhat false acceptance while retaining hardhat recall >= target_recall.
    Validation set must contain both classes (0 and 1).
    If no threshold meets target_recall, marks gate as unmet without fabricating.
    """
    if (
        isinstance(target_recall, bool)
        or not isinstance(target_recall, (int, float))
        or not math.isfinite(target_recall)
        or not (0.0 < float(target_recall) <= 1.0)
    ):
        raise ValueError(
            f"target_recall must be a finite float in (0.0, 1.0], got {target_recall!r}"
        )

    if not isinstance(probs, (list, tuple)):
        probs = list(probs)
    if not isinstance(labels, (list, tuple)):
        labels = list(labels)

    if len(probs) != len(labels):
        raise ValueError(f"Length mismatch: len(probs)={len(probs)} vs len(labels)={len(labels)}")
    if not labels:
        raise ValueError("Cannot select threshold on empty validation set")

    has_0 = False
    has_1 = False
    for idx, (p, lbl) in enumerate(zip(probs, labels)):
        if (
            isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or not (0.0 <= float(p) <= 1.0)
        ):
            raise ValueError(f"Invalid probability at index {idx}: {p!r} (must be in [0.0, 1.0])")
        if isinstance(lbl, bool) or lbl not in (0, 1):
            raise ValueError(f"Malformed label at index {idx}: {lbl!r} (must be 0 or 1)")
        if lbl == 0:
            has_0 = True
        if lbl == 1:
            has_1 = True

    if not (has_0 and has_1):
        raise ValueError(
            f"select_val_threshold requires validation set containing both classes (0 and 1), "
            f"got counts: 0={labels.count(0)}, 1={labels.count(1)}"
        )

    grid = [round(i / num_grid_steps, 6) for i in range(num_grid_steps + 1)]
    candidates = sorted(set(grid + [round(float(p), 6) for p in probs]))

    feasible_candidates: list[tuple[int, float, float, dict[str, Any]]] = []
    all_evaluated: list[tuple[float, float, dict[str, Any]]] = []

    for t in candidates:
        preds = [0 if p >= t else 1 for p in probs]
        metrics = compute_binary_metrics(labels, preds)
        recall = metrics["hardhat_recall"]
        fp = metrics["fp"]
        f1 = metrics["f1"] if metrics["f1"] is not None else -1.0
        if recall is not None:
            all_evaluated.append((recall, t, metrics))
            if recall >= float(target_recall):
                feasible_candidates.append((fp, -t, -f1, metrics))

    if feasible_candidates:
        feasible_candidates.sort()
        _, best_neg_t, _, best_metrics = feasible_candidates[0]
        best_t = -best_neg_t
        return {
            "threshold": float(best_t),
            "feasible": True,
            "gate": "met",
            "target_recall": float(target_recall),
            "hardhat_recall": best_metrics["hardhat_recall"],
            "nonhardhat_far": best_metrics["nonhardhat_far"],
            "metrics": best_metrics,
        }

    all_evaluated.sort(key=lambda x: (-x[0], x[1]))
    fallback_recall, fallback_t, _ = all_evaluated[0] if all_evaluated else (0.0, 0.5, {})
    preds_05 = [0 if p >= 0.5 else 1 for p in probs]
    m05 = compute_binary_metrics(labels, preds_05)
    return {
        "threshold": 0.5,
        "feasible": False,
        "gate": "unmet",
        "target_recall": float(target_recall),
        "hardhat_recall": m05["hardhat_recall"],
        "nonhardhat_far": m05["nonhardhat_far"],
        "metrics": m05,
        "reason": (
            f"No threshold achieved target hardhat recall >= {target_recall} "
            f"(max achieved: {fallback_recall:.4f} at t={fallback_t:.4f})"
        ),
    }


def _is_64_hex(val: Any) -> bool:
    """Validate whether val is a valid 64-character hexadecimal SHA-256 string."""
    if not isinstance(val, str) or len(val) != 64:
        return False
    try:
        int(val, 16)
        return True
    except ValueError:
        return False


def validate_head_params(params: dict[str, Any]) -> dict[str, Any]:
    """Validate JSON logistic head parameters schema and finite values."""
    if not isinstance(params, dict):
        raise ValueError("head_params must be a dictionary")

    weights = params.get("coefficients", params.get("weights"))
    if not isinstance(weights, list) or len(weights) != FEATURE_DIM:
        raise ValueError(f"coefficients must be a list of {FEATURE_DIM} finite floats")
    for idx, w in enumerate(weights):
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w):
            raise ValueError(f"coefficients[{idx}] must be a finite float, got {w!r}")

    bias = params.get("bias")
    if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not math.isfinite(bias):
        raise ValueError(f"bias must be a finite float, got {bias!r}")

    threshold = params.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not (0.0 <= float(threshold) <= 1.0)
    ):
        raise ValueError(f"threshold must be a finite float in [0.0, 1.0], got {threshold!r}")

    crop_expansion = params.get("crop_expansion", DEFAULT_CROP_EXPANSION)
    if (
        isinstance(crop_expansion, bool)
        or not isinstance(crop_expansion, (int, float))
        or not math.isfinite(crop_expansion)
        or not (0.0 <= float(crop_expansion) <= 0.5)
    ):
        raise ValueError(f"crop_expansion must be in [0.0, 0.5], got {crop_expansion!r}")

    encoder_sha256 = params.get("encoder_sha256")
    if not isinstance(encoder_sha256, str) or not encoder_sha256.strip():
        raise ValueError("encoder_sha256 must be a non-empty string")
    if encoder_sha256.lower() != EXPECTED_CLIP_SHA256.lower():
        raise ValueError(
            f"encoder_sha256 mismatch: expected {EXPECTED_CLIP_SHA256}, got {encoder_sha256}"
        )

    validated = {
        "coefficients": [float(w) for w in weights],
        "bias": float(bias),
        "threshold": float(threshold),
        "crop_expansion": float(crop_expansion),
        "encoder_sha256": encoder_sha256.lower(),
        "target_classes": dict(TARGET_CLASSES),
    }

    if "source_manifest_sha256" in params and params["source_manifest_sha256"] is not None:
        sm_sha = params["source_manifest_sha256"]
        if not _is_64_hex(sm_sha):
            raise ValueError(
                f"source_manifest_sha256 must be a valid 64-hex SHA-256 string, got {sm_sha!r}"
            )
        validated["source_manifest_sha256"] = str(sm_sha).lower()

    if "dataset_manifest_sha256" in params and params["dataset_manifest_sha256"] is not None:
        dm_sha = params["dataset_manifest_sha256"]
        if not _is_64_hex(dm_sha):
            raise ValueError(
                f"dataset_manifest_sha256 must be a valid 64-hex SHA-256 string, got {dm_sha!r}"
            )
        validated["dataset_manifest_sha256"] = str(dm_sha).lower()

    for k in ("threshold_gate", "threshold_feasible", "architecture", "feature_dim", "created_at"):
        if k in params:
            validated[k] = params[k]

    return validated


def predict_prob(
    features: Sequence[Sequence[float]] | torch.Tensor,
    weights: Sequence[float],
    bias: float,
) -> list[float]:
    """Compute p(hardhat) = sigmoid(X @ w + b) for normalized L2 features."""
    if isinstance(features, torch.Tensor):
        x = features.detach().cpu().float()
    else:
        x = torch.tensor(features, dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32).view(-1, 1)
    b = float(bias)
    with torch.no_grad():
        logits = torch.matmul(x, w).squeeze(-1) + b
        probs = torch.sigmoid(logits).tolist()
    if isinstance(probs, float):
        probs = [probs]
    for p in probs:
        if not math.isfinite(p):
            raise RuntimeError("Non-finite probability computed by logistic head")
    return [float(p) for p in probs]


def predict_detection(
    raw_det: dict[str, Any],
    p_hardhat: float,
    threshold: float,
) -> dict[str, Any]:
    """Predict label and record probability while strictly preserving raw detection confidence."""
    if not isinstance(raw_det, dict):
        raise TypeError(f"raw_det must be a dictionary, got {type(raw_det)!r}")

    if (
        isinstance(p_hardhat, bool)
        or not isinstance(p_hardhat, (int, float))
        or not math.isfinite(p_hardhat)
        or not (0.0 <= float(p_hardhat) <= 1.0)
    ):
        raise ValueError(f"p_hardhat must be a finite float in [0.0, 1.0], got {p_hardhat!r}")

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not (0.0 <= float(threshold) <= 1.0)
    ):
        raise ValueError(f"threshold must be a finite float in [0.0, 1.0], got {threshold!r}")

    item = copy.deepcopy(raw_det)
    p = float(p_hardhat)
    t = float(threshold)
    is_hardhat = p >= t

    pred_class_id = 0 if is_hardhat else 1
    pred_label = "hat" if is_hardhat else "person"
    pred_name = TARGET_CLASSES[pred_class_id]

    p_nonhardhat = float(1.0 - p)
    label_confidence = p if is_hardhat else p_nonhardhat

    raw_conf = raw_det.get("confidence", raw_det.get("conf"))
    raw_class_id = raw_det.get("classId", raw_det.get("rawClassId"))

    item["classId"] = pred_class_id
    item["label"] = pred_label
    item["rawClassId"] = raw_class_id
    item["rawConfidence"] = raw_conf
    item["detection_confidence"] = raw_conf
    if raw_conf is not None:
        item["confidence"] = raw_conf

    item["supervised_head"] = {
        "probability_hardhat": p,
        "probability_nonhardhat": p_nonhardhat,
        "label_confidence": label_confidence,
        "threshold": t,
        "predicted_label": pred_class_id,
        "predicted_name": pred_name,
        "raw_confidence": raw_conf,
        "raw_class_id": raw_class_id,
    }
    return item


def load_clip_encoder(
    root: Path,
    device: str = "cpu",
    config_path: Path | None = None,
) -> tuple[Any, Any, str, dict[str, Any]]:
    """Load official bundled CLIP ViT-B/32 encoder with validated weights hash."""
    root = Path(root).resolve()
    if config_path is None:
        cfg_file = root / "backend" / "verifier" / "config.json"
    else:
        cfg_file = Path(config_path)
        cfg_file = (root / cfg_file).resolve() if not cfg_file.is_absolute() else cfg_file.resolve()

    if not cfg_file.is_file():
        raise OSError(f"Verifier config file not found: {cfg_file}")

    config_dict = json.loads(cfg_file.read_text(encoding="utf-8"))
    validated_config, resolved_weights = validate_config(config_dict, root)

    if not resolved_weights.is_file():
        raise OSError(f"CLIP weights file not found: {resolved_weights}")

    stat = resolved_weights.stat()
    if stat.st_size != EXPECTED_CLIP_SIZE:
        raise ValueError(
            f"CLIP weights size mismatch: expected {EXPECTED_CLIP_SIZE}, got {stat.st_size}"
        )

    actual_sha = stream_sha256(resolved_weights)
    if actual_sha.lower() != EXPECTED_CLIP_SHA256.lower():
        raise ValueError(
            f"CLIP weights SHA256 mismatch: expected {EXPECTED_CLIP_SHA256}, got {actual_sha}"
        )

    clip_mod = _get_clip_module(root)
    model, preprocess = clip_mod.load(str(resolved_weights), device=device, jit=False)
    model.eval()
    return model, preprocess, actual_sha, validated_config
