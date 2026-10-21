#!/usr/bin/env python3
"""
audit_helmet_pipeline.py
========================
Bounded full-image audit of existing backend.helmet_verifier load_verifier(ROOT, config_path)
and Ultralytics YOLO models.

Evaluates fixed-confidence recall (conf=0.35, IoU>=0.5) on a deterministic 64-image sample
from ORIGINAL datasets/shwd_yolo_v1/images/val with labels/val.
Also evaluates a 16-case regression suite (15 occlusion challenge cases + 1 user cloth case).
Performs scientific parity checks against scripts.probe_helmet_verifier exposed helpers.

CLI Options:
  --config       Required path to verifier configuration JSON
  --weights      Required repeatable path to detector weights (.pt)
  --out          Required new output directory (refuses existing completed result)
  --limit        Deterministic sample limit of validation images (default: 64)
  --threads      Number of CPU threads for PyTorch (default: 2)
  --batch        Batch size for crop scoring (default: 16)
  --val-dataset  Path to validation dataset root (default: datasets/shwd_yolo_v1)
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

# ------------------------------------------------------------------------------
# Project Root, Paths & Environment Setup (CPU only, no runtime download)
# ------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent

# Register sys.path for ROOT and bundled .runtime-verifier
runtime_verifier = ROOT / ".runtime-verifier"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if runtime_verifier.is_dir() and str(runtime_verifier) not in sys.path:
    sys.path.insert(0, str(runtime_verifier))

# Set project-internal YOLO config directory before importing ultralytics
yolo_cfg_dir = ROOT / ".yolo_config"
yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(yolo_cfg_dir)

# Now safely import backend verifier, probe helpers, and ultralytics
from backend.helmet_verifier import HelmetVerifier, load_verifier
from scripts.probe_helmet_verifier import crop_box, encode_prompts, score_crops
from ultralytics import YOLO


# ==============================================================================
# Hashing & Serialization Utilities
# ==============================================================================

def compute_sha256(filepath: str | Path) -> str:
    """Computes SHA-256 hash of a file via chunked streaming."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def make_finite(obj: Any) -> Any:
    """
    Recursively validates floats to ensure finite JSON serialization.
    Raises ValueError on non-finite floats (NaN, Inf, -Inf).
    """
    if obj is None:
        return None
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered during serialization: {obj!r}")
        return val
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return {str(k): make_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_finite(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [make_finite(v) for v in sorted(list(obj))]
    return obj


def update_status(
    out_dir: Path,
    phase: str,
    progress: float,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    """Writes status.json progress report in out_dir."""
    status_file = out_dir / "status.json"
    payload = {
        "phase": phase,
        "progress": round(float(progress), 4),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "details": details or {},
    }
    with open(status_file, "w", encoding="utf-8") as f:
        json.dump(make_finite(payload), f, indent=2, allow_nan=False)


def resolve_regression_image_path(raw_path: str, root: Path) -> Path:
    """Robustly resolves case image paths across platforms and working dirs."""
    p = Path(raw_path)
    if p.exists():
        return p

    cand = root / raw_path
    if cand.exists():
        return cand

    parts = p.parts
    if "docs" in parts:
        idx = parts.index("docs")
        cand = root.joinpath(*parts[idx:])
        if cand.exists():
            return cand

    candidates = [
        root / "docs" / "model-quality" / "occlusion-challenge-v1" / "images" / p.name,
        root / "docs" / "model-quality" / "cloth-20261021" / p.name,
    ]
    for c in candidates:
        if c.exists():
            return c

    raise FileNotFoundError(f"Regression image not found: {raw_path}")


# ==============================================================================
# Spy & Scientific Parity Check
# ==============================================================================

class PreprocessSpy:
    """
    Spy wrapper around verifier._preprocess to capture the exact PIL Image
    crops produced by runtime verifier without copying or altering its algorithm.
    """
    def __init__(self, original_preprocess: Callable[[Image.Image], torch.Tensor]) -> None:
        self.original_preprocess = original_preprocess
        self.captured_crops: List[Image.Image] = []

    def __call__(self, img: Image.Image) -> torch.Tensor:
        self.captured_crops.append(img)
        return self.original_preprocess(img)


def check_prototype_parity(
    verifier: HelmetVerifier,
    device: str = "cpu",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Checks that runtime verifier text prototypes match scripts.probe_helmet_verifier.encode_prompts.
    Compares prototype cosine matrices and asserts max abs diff <= 1e-5.
    Fails on mismatch, not merely reports pass.
    """
    prompt_ensembles = {
        "positive": verifier.positive_prompts,
        "negative": verifier.negative_prompts,
    }
    probe_prototypes = encode_prompts(verifier._model, prompt_ensembles, device=device)

    v_pos = verifier._prototype.cpu()
    p_pos = probe_prototypes["pos_prototype"]
    if v_pos.shape != p_pos.shape:
        raise ValueError(
            f"Positive prototype shape mismatch: verifier {v_pos.shape} vs probe {p_pos.shape}"
        )

    pos_max_abs_diff = float(torch.max(torch.abs(v_pos - p_pos)).item())
    pos_cos = float(torch.sum(v_pos * p_pos).item())
    if pos_max_abs_diff > 1e-5:
        raise ValueError(
            f"Parity check failed: positive prototype max abs diff {pos_max_abs_diff:.8e} > 1e-5 (cos={pos_cos:.8f})"
        )

    v_neg = verifier._neg_prototypes.cpu()
    p_neg = probe_prototypes["neg_prototypes"]
    if v_neg.shape != p_neg.shape:
        raise ValueError(
            f"Negative prototypes shape mismatch: verifier {v_neg.shape} vs probe {p_neg.shape}"
        )

    neg_max_abs_diff = float(torch.max(torch.abs(v_neg - p_neg)).item())
    neg_cos_diag = torch.diag(v_neg @ p_neg.T)
    neg_diag_min_cos = float(torch.min(neg_cos_diag).item())
    if neg_max_abs_diff > 1e-5:
        raise ValueError(
            f"Parity check failed: negative prototypes max abs diff {neg_max_abs_diff:.8e} > 1e-5 "
            f"(min_diag_cos={neg_diag_min_cos:.8f})"
        )

    v_cross = v_pos @ v_neg.T
    p_cross = p_pos @ p_neg.T
    cross_max_abs_diff = float(torch.max(torch.abs(v_cross - p_cross)).item())
    if cross_max_abs_diff > 1e-5:
        raise ValueError(
            f"Parity check failed: cross prototype cosine matrix max abs diff {cross_max_abs_diff:.8e} > 1e-5"
        )

    summary = {
        "passed": True,
        "prototype_pos_max_abs_diff": pos_max_abs_diff,
        "prototype_pos_cosine": pos_cos,
        "prototype_neg_max_abs_diff": neg_max_abs_diff,
        "prototype_neg_min_diag_cosine": neg_diag_min_cos,
        "prototype_cross_max_abs_diff": cross_max_abs_diff,
    }
    return probe_prototypes, summary


# ==============================================================================
# Bounding Box & Matching Utilities
# ==============================================================================

def box_iou(box1: Sequence[float], box2: Sequence[float]) -> float:
    """Computes exact IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    area1 = max(0.0, float(box1[2]) - float(box1[0])) * max(0.0, float(box1[3]) - float(box1[1]))
    area2 = max(0.0, float(box2[2]) - float(box2[0])) * max(0.0, float(box2[3]) - float(box2[1]))
    union = area1 + area2 - inter_area
    if union <= 0.0:
        return 0.0
    return float(inter_area / union)


def match_raw_candidates_to_gt(
    gt_boxes: List[Dict[str, Any]],
    raw_detections: List[Dict[str, Any]],
    verified_detections: List[Dict[str, Any]],
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Greedy one-to-one matching between raw class 0 (hat) candidates and GT class 0 boxes.
    Sorted descending by IoU (>= 0.5), tie-broken deterministically by candidate confidence.
    Never double-matches candidates or ground truth.
    """
    gt_hat_indices = [idx for idx, gt in enumerate(gt_boxes) if gt["classId"] == 0]
    cand_hat_indices = [idx for idx, det in enumerate(raw_detections) if det["classId"] == 0]

    pairs = []
    for c_idx in cand_hat_indices:
        c_box = raw_detections[c_idx]["box"]
        c_conf = float(raw_detections[c_idx].get("confidence", 0.0))
        for g_idx in gt_hat_indices:
            g_box = gt_boxes[g_idx]["box"]
            iou_val = box_iou(c_box, g_box)
            if iou_val >= iou_threshold:
                pairs.append((iou_val, c_conf, c_idx, g_idx))

    # Descending by IoU, then candidate confidence, then index order
    pairs.sort(key=lambda x: (x[0], x[1], -x[2], -x[3]), reverse=True)

    matched_cands: Set[int] = set()
    matched_gts: Set[int] = set()
    matches: List[Dict[str, Any]] = []

    for iou_val, c_conf, c_idx, g_idx in pairs:
        if c_idx not in matched_cands and g_idx not in matched_gts:
            matched_cands.add(c_idx)
            matched_gts.add(g_idx)
            v_det = verified_detections[c_idx]
            v_class = v_det["classId"]
            v_info = v_det.get("verification", {})
            v_status = v_info.get("status", "unknown")
            v_reason = v_info.get("reason")
            v_margin = v_info.get("margin")
            matches.append({
                "cand_index": c_idx,
                "gt_index": g_idx,
                "iou": float(iou_val),
                "confidence": float(c_conf),
                "cand_box": [float(c) for c in raw_detections[c_idx]["box"]],
                "gt_box": [float(c) for c in gt_boxes[g_idx]["box"]],
                "verified_class_id": int(v_class),
                "verified_status": str(v_status),
                "rejection_reason": v_reason,
                "margin": v_margin,
            })

    unmatched_gt_indices = [g for g in gt_hat_indices if g not in matched_gts]
    unmatched_cand_indices = [c for c in cand_hat_indices if c not in matched_cands]

    return {
        "matches": matches,
        "matched_cands": sorted(list(matched_cands)),
        "matched_gts": sorted(list(matched_gts)),
        "unmatched_gt_indices": unmatched_gt_indices,
        "unmatched_cand_indices": unmatched_cand_indices,
    }


# ==============================================================================
# Dataset Scanning & Deterministic Sampling
# ==============================================================================

def scan_and_sample_val_split(
    dataset_root: Path,
    limit: int = 64,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Deterministically samples exactly `limit` full images from datasets/shwd_yolo_v1/images/val.
    Parses and validates actual YOLO annotations (0=hat, 1=person), bboxes finite and clipped.
    Fails clearly on missing or malformed images/labels.
    Returns list of image specifications and list of image SHA256 hashes.
    """
    images_dir = dataset_root / "images" / "val"
    labels_dir = dataset_root / "labels" / "val"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing validation images directory: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing validation labels directory: {labels_dir}")

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_img_files = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in valid_exts],
        key=lambda p: p.name,
    )
    if not all_img_files:
        raise FileNotFoundError(f"No valid image files found in: {images_dir}")

    # Deterministic sampling with seed 42
    if len(all_img_files) <= limit:
        selected_files = all_img_files
    else:
        rng = random.Random(seed)
        selected_files = sorted(rng.sample(all_img_files, limit), key=lambda p: p.name)

    records: List[Dict[str, Any]] = []
    shas: List[str] = []

    for img_path in selected_files:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            raise FileNotFoundError(f"Missing label file for validation image {img_path}: {lbl_path}")

        try:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
                if img_w <= 0 or img_h <= 0:
                    raise ValueError(f"Non-positive image dimensions ({img_w}, {img_h})")
        except Exception as exc:
            raise RuntimeError(f"Corrupt or unreadable validation image at {img_path}: {exc}") from exc

        try:
            label_text = lbl_path.read_text(encoding="utf-8")
        except Exception as exc:
            raise RuntimeError(f"Failed to read validation label file at {lbl_path}: {exc}") from exc

        gt_boxes: List[Dict[str, Any]] = []
        for line_idx, raw_line in enumerate(label_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(
                    f"Malformed YOLO label on line {line_idx} in {lbl_path}: expected 5 tokens, got {len(parts)} ({line!r})"
                )
            try:
                cls_id = int(parts[0])
                xc = float(parts[1])
                yc = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
            except ValueError as exc:
                raise ValueError(
                    f"Malformed numeric values on line {line_idx} in {lbl_path}: {line!r}"
                ) from exc

            if cls_id not in (0, 1):
                raise ValueError(
                    f"Invalid YOLO class id {cls_id} on line {line_idx} in {lbl_path}: expected 0 (hat) or 1 (person)"
                )

            for val, name in [(xc, "xc"), (yc, "yc"), (bw, "bw"), (bh, "bh")]:
                if not math.isfinite(val):
                    raise ValueError(
                        f"Non-finite bbox coordinate {name}={val} on line {line_idx} in {lbl_path}"
                    )

            if bw <= 0.0 or bh <= 0.0:
                raise ValueError(
                    f"Non-positive bbox dimensions (bw={bw}, bh={bh}) on line {line_idx} in {lbl_path}"
                )

            x1 = (xc - bw / 2.0) * img_w
            y1 = (yc - bh / 2.0) * img_h
            x2 = (xc + bw / 2.0) * img_w
            y2 = (yc + bh / 2.0) * img_h

            if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
                raise ValueError(
                    f"Non-finite pixel coordinates [{x1}, {y1}, {x2}, {y2}] on line {line_idx} in {lbl_path}"
                )

            # Finite and clipped coordinates within [0, img_w] and [0, img_h]
            cx1 = max(0.0, min(float(img_w), x1))
            cy1 = max(0.0, min(float(img_h), y1))
            cx2 = max(0.0, min(float(img_w), x2))
            cy2 = max(0.0, min(float(img_h), y2))

            if cx2 <= cx1 or cy2 <= cy1:
                raise ValueError(
                    f"Bbox outside image bounds or empty after clipping: original=[{x1}, {y1}, {x2}, {y2}] "
                    f"clipped=[{cx1}, {cy1}, {cx2}, {cy2}] on line {line_idx} in {lbl_path}"
                )

            gt_boxes.append({
                "classId": cls_id,
                "label": "hat" if cls_id == 0 else "person",
                "box": [float(cx1), float(cy1), float(cx2), float(cy2)],
                "area": float((cx2 - cx1) * (cy2 - cy1)),
            })

        img_sha = compute_sha256(img_path)
        shas.append(img_sha)

        records.append({
            "stem": img_path.stem,
            "image_path": str(img_path),
            "label_path": str(lbl_path),
            "image_sha256": img_sha,
            "width": int(img_w),
            "height": int(img_h),
            "ground_truth": gt_boxes,
        })

    return records, shas


# ==============================================================================
# Regression Suite Loader
# ==============================================================================

def load_regression_items(root: Path) -> List[Dict[str, Any]]:
    """
    Loads 15 cases from docs/model-quality/occlusion-challenge-v1/cases.json
    plus cloth case from docs/model-quality/cloth-20261021/camera-panel-crop.png.
    Preserves kind, category, group, object_type; expected_hat_count = 0.
    """
    cases_json_path = root / "docs" / "model-quality" / "occlusion-challenge-v1" / "cases.json"
    cloth_img_path = root / "docs" / "model-quality" / "cloth-20261021" / "camera-panel-crop.png"

    if not cases_json_path.is_file():
        raise FileNotFoundError(f"Missing occlusion challenge cases.json: {cases_json_path}")
    if not cloth_img_path.is_file():
        raise FileNotFoundError(f"Missing cloth case image: {cloth_img_path}")

    with open(cases_json_path, "r", encoding="utf-8") as f:
        challenge_cases = json.load(f)

    items: List[Dict[str, Any]] = []
    for c in challenge_cases:
        resolved_img = resolve_regression_image_path(c["image"], root)
        kind = c.get("kind", "synthetic_construction")
        cat = "user_regression" if kind == "known_user_regression" else kind
        items.append({
            "id": c["id"],
            "image_path": str(resolved_img),
            "expected_hat_count": int(c.get("expected_hat_count", 0)),
            "kind": kind,
            "category": cat,
            "group": c.get("group", "challenge"),
            "object_type": c.get("object_type"),
            "labels": c.get("labels"),
        })

    # 16th case: cloth regression
    items.append({
        "id": "user_cloth_head_cover_20261021",
        "image_path": str(cloth_img_path.resolve()),
        "expected_hat_count": 0,
        "kind": "known_user_regression",
        "category": "user_regression",
        "group": "user_regression",
        "object_type": "clothing_over_head",
        "labels": None,
    })

    return items


# ==============================================================================
# Contact Sheet Generator
# ==============================================================================

def create_audit_contact_sheet(
    sample_records: List[Dict[str, Any]],
    out_path: Path,
    cols: int = 4,
    cell_img_size: int = 180,
    banner_height: int = 44,
    pad: int = 10,
) -> None:
    """
    Renders visual contact sheet of actual real positives retained/rejected
    and user regression challenge cases with clear visual borders and diagnostics.
    """
    if not sample_records:
        return

    n_samples = len(sample_records)
    rows = int(math.ceil(n_samples / cols))
    cell_w = cell_img_size
    cell_h = cell_img_size + banner_height

    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = pad + rows * (cell_h + pad)

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(30, 30, 32))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    border_color_green = (34, 197, 94)   # Green for desired outcome
    border_color_red = (239, 68, 68)     # Red for loss or persistent FP
    banner_bg = (18, 18, 20)

    for idx, rec in enumerate(sample_records):
        col = idx % cols
        row = idx // cols
        x0 = pad + col * (cell_w + pad)
        y0 = pad + row * (cell_h + pad)

        crop_img: Image.Image = rec["crop"]
        is_success: bool = rec.get("success", False)
        tag: str = rec.get("tag", "SAMPLE")
        status_text: str = rec.get("status", "UNKNOWN")
        margin_val = rec.get("margin")
        info_text: str = rec.get("info", "")

        # Resize crop image to thumbnail preserving aspect ratio
        thumb = crop_img.copy()
        thumb.thumbnail((cell_w, cell_img_size), Image.Resampling.LANCZOS)
        thumb_cell = Image.new("RGB", (cell_w, cell_img_size), color=(15, 15, 16))
        tx = (cell_w - thumb.width) // 2
        ty = (cell_img_size - thumb.height) // 2
        thumb_cell.paste(thumb, (tx, ty))

        sheet.paste(thumb_cell, (x0, y0))

        banner_y0 = y0 + cell_img_size
        draw.rectangle([x0, banner_y0, x0 + cell_w, y0 + cell_h], fill=banner_bg)

        b_color = border_color_green if is_success else border_color_red
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], outline=b_color, width=2)

        # Line 1: Tag and status
        line1 = f"[{tag}] {status_text}"
        draw.text((x0 + 5, banner_y0 + 4), line1, fill=b_color, font=font)

        # Line 2: Margin and info
        m_str = f"m:{float(margin_val):+.3f}" if margin_val is not None else "m:null"
        line2 = f"{m_str} {info_text}"[:28]
        draw.text((x0 + 5, banner_y0 + 22), line2, fill=(210, 210, 210), font=font)

    sheet.save(out_path, format="PNG")


# ==============================================================================
# Main Audit Flow
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bounded full-image audit of helmet verification pipeline."
    )
    parser.add_argument(
        "--config",
        required=True,
        type=str,
        help="Path to verifier configuration JSON",
    )
    parser.add_argument(
        "--weights",
        required=True,
        action="append",
        nargs="+",
        type=str,
        help="Path to YOLO detector weights (.pt); repeatable",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=str,
        help="New output directory for audit artifacts",
    )
    parser.add_argument(
        "--limit",
        default=64,
        type=int,
        help="Deterministic sample limit of validation images (default: 64)",
    )
    parser.add_argument(
        "--threads",
        default=2,
        type=int,
        help="Number of CPU threads for PyTorch (default: 2)",
    )
    parser.add_argument(
        "--batch",
        default=16,
        type=int,
        help="Batch size for crop scoring (default: 16)",
    )
    parser.add_argument(
        "--val-dataset",
        default="datasets/shwd_yolo_v1",
        type=str,
        help="Path to validation dataset root (default: datasets/shwd_yolo_v1)",
    )

    args = parser.parse_args()

    # Flatten and deduplicate weights while preserving order
    flattened_weights: List[str] = []
    for item in args.weights:
        if isinstance(item, list):
            flattened_weights.extend(item)
        else:
            flattened_weights.append(item)
    seen_w: Set[str] = set()
    detector_weights_list: List[str] = []
    for w in flattened_weights:
        if w not in seen_w:
            seen_w.add(w)
            detector_weights_list.append(w)

    if not detector_weights_list:
        raise ValueError("At least one detector weights path must be supplied via --weights")

    if args.limit <= 0:
        raise ValueError(f"--limit must be a strictly positive integer (> 0), got {args.limit}")
    if args.threads <= 0:
        raise ValueError(f"--threads must be a strictly positive integer (> 0), got {args.threads}")
    if args.batch <= 0:
        raise ValueError(f"--batch must be a strictly positive integer (> 0), got {args.batch}")

    # Set PyTorch CPU threads
    torch.set_num_threads(args.threads)
    device = "cpu"

    # Verify and prepare output directory; refuse existing completed report
    out_dir = Path(args.out).resolve()
    result_file = out_dir / "result.json"
    if result_file.is_file():
        try:
            with open(result_file, "r", encoding="utf-8") as rf:
                existing = json.load(rf)
                if existing.get("completed") is True:
                    sys.exit(f"Refusing to overwrite existing completed result at: {result_file}")
        except Exception:
            pass
    out_dir.mkdir(parents=True, exist_ok=True)

    update_status(out_dir, "initialized", 0.05, {"out_dir": str(out_dir)})

    # Resolve verifier config
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Verifier config file not found: {config_path}")
    config_sha = compute_sha256(config_path)

    # --------------------------------------------------------------------------
    # 1. Load Verifier & Perform Prototype Parity Check
    # --------------------------------------------------------------------------
    update_status(out_dir, "loading_verifier", 0.10)
    verifier = load_verifier(ROOT, config_path)
    verifier_info = verifier.verification_info()

    update_status(out_dir, "checking_prototype_parity", 0.15)
    probe_prototypes, prototype_parity = check_prototype_parity(verifier, device=device)

    # --------------------------------------------------------------------------
    # 2. Scan & Deterministically Sample Validation Split
    # --------------------------------------------------------------------------
    update_status(out_dir, "sampling_validation_data", 0.20)
    val_dataset_path = Path(args.val_dataset)
    if not val_dataset_path.is_absolute():
        val_dataset_path = (ROOT / val_dataset_path).resolve()

    val_records, val_shas = scan_and_sample_val_split(
        dataset_root=val_dataset_path,
        limit=args.limit,
        seed=42,
    )

    # --------------------------------------------------------------------------
    # 3. Load 16 Regression Cases (Occlusion Challenge + Cloth Case)
    # --------------------------------------------------------------------------
    regression_items = load_regression_items(ROOT)

    # --------------------------------------------------------------------------
    # 4. Evaluate Each Detector Model
    # --------------------------------------------------------------------------
    models_report: Dict[str, Any] = {}
    contact_sheet_samples: List[Dict[str, Any]] = []

    # Parity check on the first 8 valid hat crops encountered
    parity_checked_crops: List[Dict[str, Any]] = []
    parity_crops_target = 8

    num_models = len(detector_weights_list)

    for m_idx, raw_w_path in enumerate(detector_weights_list):
        w_path = Path(raw_w_path)
        if not w_path.is_absolute():
            w_path = (ROOT / w_path).resolve()
        if not w_path.is_file():
            raise FileNotFoundError(f"Detector weights file not found: {w_path}")

        detector_sha = compute_sha256(w_path)
        model_name = w_path.stem

        phase_base = 0.25 + 0.65 * (m_idx / num_models)
        update_status(
            out_dir,
            f"evaluating_{model_name}",
            phase_base,
            {"model": model_name, "weights": str(w_path)},
        )

        detector = YOLO(str(w_path), task="detect")

        # Validation split evaluation
        per_image_results: List[Dict[str, Any]] = []
        raw_det_times: List[float] = []
        verifier_times: List[float] = []
        total_times: List[float] = []

        total_gt_hats = 0
        total_gt_persons = 0
        total_raw_hats = 0
        total_raw_persons = 0
        total_verified_hats = 0
        total_verified_persons = 0
        total_verified_uncertain = 0

        total_matched_raw_true_hats = 0
        total_retained_matched_true_hats = 0
        loss_tinyregion = 0
        loss_semantic = 0
        loss_by_reason_dict: Dict[str, int] = {"tinyregion": 0, "semantic": 0}

        total_raw_unmatched_hats = 0
        total_verified_unmatched_hats = 0

        for img_idx, rec in enumerate(val_records):
            img_p = Path(rec["image_path"])

            # 1. Detector Full Image Predict (conf=0.35, imgsz=640, rect=False, iou=0.7, max_det=300, CPU)
            t0_det = time.perf_counter()
            det_results = detector.predict(
                source=str(img_p),
                device=device,
                conf=0.35,
                imgsz=640,
                rect=False,
                iou=0.7,
                max_det=300,
                verbose=False,
            )
            t1_det = time.perf_counter()
            det_ms = (t1_det - t0_det) * 1000.0

            r = det_results[0]
            raw_dets: List[Dict[str, Any]] = []
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy_arr = r.boxes.xyxy.cpu().numpy()
                cls_arr = r.boxes.cls.cpu().numpy()
                conf_arr = r.boxes.conf.cpu().numpy()
                for b_i in range(len(xyxy_arr)):
                    c_id = int(cls_arr[b_i])
                    raw_dets.append({
                        "classId": c_id,
                        "label": "hat" if c_id == 0 else "person",
                        "box": [float(coord) for coord in xyxy_arr[b_i]],
                        "confidence": float(conf_arr[b_i]),
                    })

            # 2. Verifier on Original PIL RGB Image
            with Image.open(img_p) as pil_im_raw:
                pil_im = pil_im_raw.convert("RGB")

            # Spy on verifier._preprocess if we still need crops for parity check
            need_crops_spy = (len(parity_checked_crops) < parity_crops_target)
            if need_crops_spy:
                spy = PreprocessSpy(verifier._preprocess)
                verifier._preprocess = spy
                try:
                    t0_v = time.perf_counter()
                    verified_dets = verifier.verify(pil_im, raw_dets)
                    t1_v = time.perf_counter()
                finally:
                    verifier._preprocess = spy.original_preprocess
            else:
                t0_v = time.perf_counter()
                verified_dets = verifier.verify(pil_im, raw_dets)
                t1_v = time.perf_counter()

            verifier_ms = (t1_v - t0_v) * 1000.0
            total_ms = det_ms + verifier_ms

            raw_det_times.append(det_ms)
            verifier_times.append(verifier_ms)
            total_times.append(total_ms)

            # 3. Perform crop parity check on up to first 8 valid hat crops
            if need_crops_spy and spy.captured_crops:
                # Identify valid hat detections that passed minSide and geometry checks
                valid_hat_dets = []
                for d in raw_dets:
                    if d["classId"] == 0:
                        b = d["box"]
                        w_box = max(0.0, min(float(pil_im.width), b[2])) - max(0.0, min(float(pil_im.width), b[0]))
                        h_box = max(0.0, min(float(pil_im.height), b[3])) - max(0.0, min(float(pil_im.height), b[1]))
                        if w_box >= verifier.min_side and h_box >= verifier.min_side:
                            valid_hat_dets.append(d)

                if len(valid_hat_dets) == len(spy.captured_crops):
                    for k in range(len(valid_hat_dets)):
                        if len(parity_checked_crops) >= parity_crops_target:
                            break
                        runtime_crop = spy.captured_crops[k]
                        canonical_crop = crop_box(
                            pil_im, valid_hat_dets[k]["box"], context_expansion=verifier.crop_expansion
                        )

                        # Check geometry
                        if runtime_crop.size != canonical_crop.size:
                            raise ValueError(
                                f"Crop geometry parity check failed: runtime size {runtime_crop.size} != "
                                f"canonical size {canonical_crop.size} for box {valid_hat_dets[k]['box']}"
                            )

                        # Check pixel bytes
                        if runtime_crop.tobytes() != canonical_crop.tobytes():
                            raise ValueError(
                                f"Crop pixel bytes parity check failed: mismatch for box {valid_hat_dets[k]['box']}"
                            )

                        # Check margin against probe score_crops helper
                        cand_scores = score_crops(
                            verifier._model,
                            verifier._preprocess,
                            [canonical_crop],
                            probe_prototypes,
                            device=device,
                            batch_size=1,
                        )
                        canonical_margin = float(cand_scores[0]["margin"])

                        # Find corresponding runtime margin in verified_dets
                        # Matches det coordinates
                        matching_v_det = None
                        for vd in verified_dets:
                            if vd.get("rawClassId") == 0 or vd["classId"] == 0:
                                if vd["box"] == valid_hat_dets[k]["box"]:
                                    matching_v_det = vd
                                    break
                        if matching_v_det is None or matching_v_det.get("verification", {}).get("margin") is None:
                            raise RuntimeError(
                                f"Failed to retrieve runtime margin for valid hat box {valid_hat_dets[k]['box']}"
                            )

                        runtime_margin = float(matching_v_det["verification"]["margin"])
                        margin_diff = abs(runtime_margin - canonical_margin)

                        if margin_diff > 1e-5:
                            raise ValueError(
                                f"Crop margin parity check failed: runtime margin {runtime_margin:.8f} vs "
                                f"canonical margin {canonical_margin:.8f}, max abs diff {margin_diff:.8e} > 1e-5"
                            )

                        parity_checked_crops.append({
                            "crop_index": len(parity_checked_crops) + 1,
                            "box": [float(c) for c in valid_hat_dets[k]["box"]],
                            "crop_size": list(runtime_crop.size),
                            "runtime_margin": runtime_margin,
                            "canonical_margin": canonical_margin,
                            "margin_abs_diff": margin_diff,
                            "geometry_match": True,
                            "pixelbytes_match": True,
                        })

            # 4. Greedy IoU matching on Class 0 candidates
            match_res = match_raw_candidates_to_gt(
                gt_boxes=rec["ground_truth"],
                raw_detections=raw_dets,
                verified_detections=verified_dets,
                iou_threshold=0.5,
            )

            # Accumulate counts
            gt_h = sum(1 for gt in rec["ground_truth"] if gt["classId"] == 0)
            gt_p = sum(1 for gt in rec["ground_truth"] if gt["classId"] == 1)
            raw_h = sum(1 for d in raw_dets if d["classId"] == 0)
            raw_p = sum(1 for d in raw_dets if d["classId"] == 1)
            ver_h = sum(1 for d in verified_dets if d["classId"] == 0)
            ver_p = sum(1 for d in verified_dets if d["classId"] == 1)
            ver_u = sum(1 for d in verified_dets if d["classId"] == 2)

            total_gt_hats += gt_h
            total_gt_persons += gt_p
            total_raw_hats += raw_h
            total_raw_persons += raw_p
            total_verified_hats += ver_h
            total_verified_persons += ver_p
            total_verified_uncertain += ver_u

            # Matched true hats
            matched_count = len(match_res["matches"])
            total_matched_raw_true_hats += matched_count

            for m in match_res["matches"]:
                if m["verified_class_id"] == 0:
                    total_retained_matched_true_hats += 1
                    # Collect sample for contact sheet (up to 8 across run)
                    if len([x for x in contact_sheet_samples if x["tag"] == "TP:HELMET"]) < 8:
                        c_box = m["cand_box"]
                        contact_sheet_samples.append({
                            "crop": crop_box(pil_im, c_box, context_expansion=verifier.crop_expansion),
                            "success": True,
                            "tag": "TP:HELMET",
                            "status": "KEPT",
                            "margin": m["margin"],
                            "info": f"{rec['stem']} m:{model_name}",
                        })
                else:
                    reason = m["rejection_reason"]
                    if reason == "small_region":
                        loss_tinyregion += 1
                        loss_by_reason_dict["tinyregion"] += 1
                    elif reason == "non_helmet_or_ambiguous":
                        loss_semantic += 1
                        loss_by_reason_dict["semantic"] += 1
                    else:
                        r_key = str(reason or "other")
                        loss_by_reason_dict[r_key] = loss_by_reason_dict.get(r_key, 0) + 1

                    # Collect rejected true positive for contact sheet
                    if len([x for x in contact_sheet_samples if x["tag"] == "FN:HELMET"]) < 8:
                        c_box = m["cand_box"]
                        contact_sheet_samples.append({
                            "crop": crop_box(pil_im, c_box, context_expansion=verifier.crop_expansion),
                            "success": False,
                            "tag": "FN:HELMET",
                            "status": f"REJ:{reason or 'unknown'}"[:14],
                            "margin": m["margin"],
                            "info": f"{rec['stem']} m:{model_name}",
                        })

            # Unmatched raw candidates
            raw_unmatched = len(match_res["unmatched_cand_indices"])
            total_raw_unmatched_hats += raw_unmatched
            for u_idx in match_res["unmatched_cand_indices"]:
                if verified_dets[u_idx]["classId"] == 0:
                    total_verified_unmatched_hats += 1

            per_image_results.append({
                "stem": rec["stem"],
                "image_path": rec["image_path"],
                "image_sha256": rec["image_sha256"],
                "image_size": [rec["width"], rec["height"]],
                "gt_counts": {"hat": gt_h, "person": gt_p},
                "raw_counts": {"hat": raw_h, "person": raw_p},
                "verified_counts": {"hat": ver_h, "person": ver_p, "uncertain": ver_u},
                "ground_truth": rec["ground_truth"],
                "raw_detections": raw_dets,
                "verified_detections": verified_dets,
                "matches": match_res["matches"],
                "unmatched_gt_indices": match_res["unmatched_gt_indices"],
                "unmatched_cand_indices": match_res["unmatched_cand_indices"],
            })

        # Latency breakdown: cold (image 0) vs warm (images 1..N-1)
        cold_det_ms = raw_det_times[0] if raw_det_times else 0.0
        cold_v_ms = verifier_times[0] if verifier_times else 0.0
        cold_tot_ms = total_times[0] if total_times else 0.0

        warm_det_list = raw_det_times[1:] if len(raw_det_times) > 1 else raw_det_times
        warm_v_list = verifier_times[1:] if len(verifier_times) > 1 else verifier_times
        warm_tot_list = total_times[1:] if len(total_times) > 1 else total_times

        warm_det_mean = float(statistics.mean(warm_det_list)) if warm_det_list else 0.0
        warm_det_median = float(statistics.median(warm_det_list)) if warm_det_list else 0.0
        warm_det_std = float(statistics.stdev(warm_det_list)) if len(warm_det_list) > 1 else 0.0

        warm_v_mean = float(statistics.mean(warm_v_list)) if warm_v_list else 0.0
        warm_v_median = float(statistics.median(warm_v_list)) if warm_v_list else 0.0
        warm_v_std = float(statistics.stdev(warm_v_list)) if len(warm_v_list) > 1 else 0.0

        warm_tot_mean = float(statistics.mean(warm_tot_list)) if warm_tot_list else 0.0
        warm_tot_median = float(statistics.median(warm_tot_list)) if warm_tot_list else 0.0
        warm_tot_std = float(statistics.stdev(warm_tot_list)) if len(warm_tot_list) > 1 else 0.0

        # Fixed confidence recall metrics
        raw_fixed_conf_recall = (
            float(total_matched_raw_true_hats / total_gt_hats) if total_gt_hats > 0 else 0.0
        )
        verified_fixed_conf_recall = (
            float(total_retained_matched_true_hats / total_gt_hats) if total_gt_hats > 0 else 0.0
        )
        retained_fraction = (
            float(total_retained_matched_true_hats / total_matched_raw_true_hats)
            if total_matched_raw_true_hats > 0 else 1.0
        )

        eliminated_unmatched = total_raw_unmatched_hats - total_verified_unmatched_hats

        val_audit_summary = {
            "GT_total": total_gt_hats,
            "matched_raw_true_hats": total_matched_raw_true_hats,
            "retained_matched_true_hats": total_retained_matched_true_hats,
            "loss_by_reason": loss_by_reason_dict,
            "loss_tinyregion": loss_tinyregion,
            "loss_semantic": loss_semantic,
            "raw_fixed_conf_recall": raw_fixed_conf_recall,
            "verified_fixed_conf_recall": verified_fixed_conf_recall,
            "retained_fraction": retained_fraction,
            "raw_unmatched_hat_count": total_raw_unmatched_hats,
            "verified_unmatched_hat_count": total_verified_unmatched_hats,
            "eliminated_unmatched_hat_count": eliminated_unmatched,
            "counts_all_classes": {
                "ground_truth": {
                    "class0_hat": total_gt_hats,
                    "class1_person": total_gt_persons,
                    "total": total_gt_hats + total_gt_persons,
                },
                "raw_detector": {
                    "class0_hat": total_raw_hats,
                    "class1_person": total_raw_persons,
                    "total": total_raw_hats + total_raw_persons,
                },
                "verified": {
                    "class0_hat": total_verified_hats,
                    "class1_person": total_verified_persons,
                    "class2_uncertain": total_verified_uncertain,
                    "total": total_verified_hats + total_verified_persons + total_verified_uncertain,
                },
            },
            "no_ap_claim": (
                "Fixed-confidence evaluation at detector conf=0.35, IoU matching threshold 0.5 on a bounded "
                "64-image validation sample. Does NOT represent an Average Precision (AP / mAP) curve or "
                "full validation split evaluation."
            ),
            "latency": {
                "cold_ms": {
                    "raw_detector": cold_det_ms,
                    "verifier": cold_v_ms,
                    "total_pipeline": cold_tot_ms,
                },
                "warm_ms": {
                    "raw_detector_mean": warm_det_mean,
                    "raw_detector_median": warm_det_median,
                    "raw_detector_std": warm_det_std,
                    "raw_detector_min": float(min(warm_det_list)) if warm_det_list else 0.0,
                    "raw_detector_max": float(max(warm_det_list)) if warm_det_list else 0.0,
                    "verifier_mean": warm_v_mean,
                    "verifier_median": warm_v_median,
                    "verifier_std": warm_v_std,
                    "verifier_min": float(min(warm_v_list)) if warm_v_list else 0.0,
                    "verifier_max": float(max(warm_v_list)) if warm_v_list else 0.0,
                    "total_pipeline_mean": warm_tot_mean,
                    "total_pipeline_median": warm_tot_median,
                    "total_pipeline_std": warm_tot_std,
                    "total_pipeline_min": float(min(warm_tot_list)) if warm_tot_list else 0.0,
                    "total_pipeline_max": float(max(warm_tot_list)) if warm_tot_list else 0.0,
                    "num_warm_images": len(warm_det_list),
                },
            },
            "per_image_results": per_image_results,
        }

        # ----------------------------------------------------------------------
        # Evaluate Regression Suite for this Detector
        # ----------------------------------------------------------------------
        regression_case_records: List[Dict[str, Any]] = []

        for reg_item in regression_items:
            r_img_p = Path(reg_item["image_path"])
            r_img_sha = compute_sha256(r_img_p)

            # Full image YOLO inference: conf=0.35, imgsz=640, rect=False, iou=0.7, max_det=300
            reg_det_res = detector.predict(
                source=str(r_img_p),
                device=device,
                conf=0.35,
                imgsz=640,
                rect=False,
                iou=0.7,
                max_det=300,
                verbose=False,
            )

            r_res = reg_det_res[0]
            r_raw_dets: List[Dict[str, Any]] = []
            if r_res.boxes is not None and len(r_res.boxes) > 0:
                xyxy_r = r_res.boxes.xyxy.cpu().numpy()
                cls_r = r_res.boxes.cls.cpu().numpy()
                conf_r = r_res.boxes.conf.cpu().numpy()
                for b_idx in range(len(xyxy_r)):
                    c_id = int(cls_r[b_idx])
                    r_raw_dets.append({
                        "classId": c_id,
                        "label": "hat" if c_id == 0 else "person",
                        "box": [float(c) for c in xyxy_r[b_idx]],
                        "confidence": float(conf_r[b_idx]),
                    })

            raw_hat_count = sum(1 for d in r_raw_dets if d["classId"] == 0)

            with Image.open(r_img_p) as r_full_im:
                r_pil_rgb = r_full_im.convert("RGB")

            r_verified_dets = verifier.verify(r_pil_rgb, r_raw_dets)
            verified_hat_count = sum(1 for d in r_verified_dets if d["classId"] == 0)
            uncertain_count = sum(1 for d in r_verified_dets if d["classId"] == 2)
            fp_elim = raw_hat_count - verified_hat_count
            matching_expected = (verified_hat_count == reg_item["expected_hat_count"])

            regression_case_records.append({
                "id": reg_item["id"],
                "image_path": str(r_img_p),
                "image_sha256": r_img_sha,
                "kind": reg_item["kind"],
                "category": reg_item["category"],
                "group": reg_item["group"],
                "object_type": reg_item["object_type"],
                "expected_hat_count": reg_item["expected_hat_count"],
                "raw_hat_count": raw_hat_count,
                "verified_hat_count": verified_hat_count,
                "uncertain_count": uncertain_count,
                "false_positives_eliminated": fp_elim,
                "matching_expected": bool(matching_expected),
                "raw_detections": r_raw_dets,
                "verified_detections": r_verified_dets,
            })

            # Collect regression crops for contact sheet
            if len([x for x in contact_sheet_samples if x["tag"].startswith("REG:")]) < 8:
                # Find crop for the candidate or thumbnail
                hat_dets = [d for d in r_verified_dets if d.get("rawClassId") == 0 or d["classId"] == 0]
                if hat_dets:
                    first_hat = hat_dets[0]
                    first_crop = crop_box(
                        r_pil_rgb, first_hat["box"], context_expansion=verifier.crop_expansion
                    )
                    c_margin = first_hat.get("verification", {}).get("margin")
                    is_elim = (first_hat["classId"] == 2)
                    contact_sheet_samples.append({
                        "crop": first_crop,
                        "success": is_elim,
                        "tag": f"REG:{reg_item['object_type'] or reg_item['id'][:6]}",
                        "status": "REJ:ELIM" if is_elim else "FP:KEPT",
                        "margin": c_margin,
                        "info": f"{reg_item['id'][:12]} m:{model_name}",
                    })
                else:
                    # Clean detection
                    contact_sheet_samples.append({
                        "crop": r_pil_rgb,
                        "success": True,
                        "tag": f"REG:{reg_item['object_type'] or reg_item['id'][:6]}",
                        "status": "0_HATS:PASS",
                        "margin": None,
                        "info": f"{reg_item['id'][:12]} m:{model_name}",
                    })

        # Category summaries for regression
        category_summaries: Dict[str, Any] = {}
        for cat_name in ["real_construction", "synthetic_construction", "user_regression"]:
            cat_cases = [c for c in regression_case_records if c["category"] == cat_name]
            cat_raw = sum(c["raw_hat_count"] for c in cat_cases)
            cat_ver = sum(c["verified_hat_count"] for c in cat_cases)
            cat_unc = sum(c["uncertain_count"] for c in cat_cases)
            cat_elim = cat_raw - cat_ver
            cat_pass = sum(1 for c in cat_cases if c["matching_expected"])
            category_summaries[cat_name] = {
                "num_cases": len(cat_cases),
                "expected_hats": sum(c["expected_hat_count"] for c in cat_cases),
                "raw_detector_hat_count": cat_raw,
                "verifier_accepted_hat_count": cat_ver,
                "uncertain_count": cat_unc,
                "false_positives_eliminated": cat_elim,
                "false_positive_elimination_rate": (
                    float(cat_elim / cat_raw) if cat_raw > 0 else 1.0
                ),
                "cases_matching_expected": cat_pass,
                "clean_pass_rate": (
                    float(cat_pass / len(cat_cases)) if cat_cases else 0.0
                ),
            }

        overall_reg_raw = sum(c["raw_hat_count"] for c in regression_case_records)
        overall_reg_ver = sum(c["verified_hat_count"] for c in regression_case_records)
        overall_reg_unc = sum(c["uncertain_count"] for c in regression_case_records)
        overall_reg_elim = overall_reg_raw - overall_reg_ver
        overall_reg_pass = sum(1 for c in regression_case_records if c["matching_expected"])
        overall_reg_summary = {
            "total_cases": len(regression_case_records),
            "expected_hats": 0,
            "total_raw_detector_hats": overall_reg_raw,
            "total_verifier_accepted_hats": overall_reg_ver,
            "total_uncertain_hats": overall_reg_unc,
            "total_false_positives_eliminated": overall_reg_elim,
            "overall_elimination_rate": (
                float(overall_reg_elim / overall_reg_raw) if overall_reg_raw > 0 else 1.0
            ),
            "overall_cases_matching_expected": overall_reg_pass,
            "overall_clean_pass_rate": float(overall_reg_pass / len(regression_case_records)),
            "disclaimer": (
                "Regression suite over 16 challenge and user cases. Bounded held-out evaluation; "
                "no threshold calibration on these cases. Does not infer head metrics without labels."
            ),
        }

        models_report[str(w_path)] = {
            "model_name": model_name,
            "detector_weights_path": str(w_path),
            "detector_weights_sha256": detector_sha,
            "detector_settings": {
                "conf": 0.35,
                "imgsz": 640,
                "rect": False,
                "iou": 0.7,
                "max_det": 300,
                "device": device,
            },
            "val_audit": val_audit_summary,
            "regression": {
                "total_cases": len(regression_case_records),
                "category_summaries": category_summaries,
                "overall_summary": overall_reg_summary,
                "cases": regression_case_records,
            },
        }

    # Verify that parity crops were checked
    if len(parity_checked_crops) < parity_crops_target:
        raise ValueError(
            f"Parity check evaluated only {len(parity_checked_crops)} valid hat crops, expected {parity_crops_target}"
        )

    max_margin_abs_diff = max(c["margin_abs_diff"] for c in parity_checked_crops)
    prototype_parity["crops_evaluated"] = len(parity_checked_crops)
    prototype_parity["max_margin_abs_diff"] = max_margin_abs_diff
    prototype_parity["crop_geometry_all_matched"] = all(c["geometry_match"] for c in parity_checked_crops)
    prototype_parity["crop_pixelbytes_all_matched"] = all(c["pixelbytes_match"] for c in parity_checked_crops)
    prototype_parity["crops"] = parity_checked_crops

    # --------------------------------------------------------------------------
    # 5. Generate Visual Contact Sheet
    # --------------------------------------------------------------------------
    update_status(out_dir, "generating_contact_sheet", 0.90)
    contact_sheet_path = out_dir / "contact_sheet.png"
    create_audit_contact_sheet(contact_sheet_samples, contact_sheet_path, cols=4)

    # --------------------------------------------------------------------------
    # 6. Assemble & Write Final Report (result.json)
    # --------------------------------------------------------------------------
    update_status(out_dir, "writing_report", 0.95)

    final_report = {
        "completed": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "audit_version": "1.0.0",
        "disclaimer": (
            "Bounded full-image audit evaluating fixed-confidence recall at conf=0.35 on a deterministic "
            "64-image sample from datasets/shwd_yolo_v1/images/val and a 16-case regression suite. "
            "Makes NO Average Precision (AP / mAP) claim across the test set."
        ),
        "environment": {
            "device": device,
            "threads": args.threads,
            "batch": args.batch,
            "yolo_config_dir": str(yolo_cfg_dir),
            "project_root": str(ROOT),
        },
        "config": {
            "config_path": str(config_path),
            "config_sha256": config_sha,
            "scoring_protocol": verifier.scoring_protocol,
            "source_revision": verifier.source_revision,
            "threshold": verifier.threshold,
            "crop_expansion": verifier.crop_expansion,
            "min_side": verifier.min_side,
            "clip_sha256": verifier.clip_sha256,
            "weights_sha256": verifier._weights_sha256,
            "positive_prompts_count": len(verifier.positive_prompts),
            "negative_categories": verifier.negative_categories,
            "verification_info": verifier_info,
        },
        "parity_check": prototype_parity,
        "validation_split": {
            "source_dataset": str(val_dataset_path),
            "seed": 42,
            "requested_limit": args.limit,
            "selected_images_count": len(val_records),
            "validation_image_shas": val_shas,
        },
        "models": models_report,
        "contact_sheet_path": str(contact_sheet_path),
    }

    with open(result_file, "w", encoding="utf-8") as rf:
        json.dump(make_finite(final_report), rf, indent=2, allow_nan=False)

    update_status(
        out_dir,
        "completed",
        1.0,
        {
            "result_file": str(result_file),
            "contact_sheet": str(contact_sheet_path),
            "models_evaluated": list(models_report.keys()),
            "parity_passed": True,
            "max_margin_abs_diff": max_margin_abs_diff,
        },
    )


if __name__ == "__main__":
    main()
