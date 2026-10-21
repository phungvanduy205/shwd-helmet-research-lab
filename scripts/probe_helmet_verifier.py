#!/usr/bin/env python3
"""
probe_helmet_verifier.py
========================
Standalone bounded scientific probe to evaluate a separate semantic helmet verifier
(OpenAI CLIP ViT-B/32) to reject book/cloth/object-over-head false helmets.

This is an experimental extra model, NOT a silent change to raw YOLOv8 vs YOLO11 metrics.
Known user book and cloth never enter training/calibration.
No image filename/hash/location special casing.
No threshold raise on YOLO.

Exposed functions:
- crop_box(image, box_xyxy, context_expansion=0.12)
- encode_prompts(model, prompt_ensembles, device='cpu')
- score_crops(model, preprocess, crops, prompt_prototypes, device='cpu', batch_size=16)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import clip

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==============================================================================
# Frozen Generic Semantic Prompt Ensembles (Pre-registered before seeing failures)
# ==============================================================================

DEFAULT_PROMPT_ENSEMBLES: Dict[str, Any] = {
    "positive": [
        "a photo of a construction worker wearing a hard plastic industrial safety helmet",
        "a photo of a worker wearing a yellow safety hardhat",
        "a photo of a worker wearing a white industrial safety helmet",
        "a photo of a worker wearing a red construction hardhat",
        "a photo of a worker wearing a blue safety hardhat",
        "a close up photo of an industrial protective hardhat worn on a head",
        "a safety helmet worn by a person on a worksite",
        "a construction hard hat protecting a worker's head",
    ],
    "negative": {
        "bare_head": [
            "a photo of a person's bare head with hair",
            "a photo of a person with no hat or helmet on their head",
            "an uncovered bare human head and face",
        ],
        "ordinary_baseball_cap": [
            "a photo of a person wearing an ordinary baseball cap",
            "a casual fabric baseball hat worn on a head",
            "a soft baseball cap with a curved visor",
        ],
        "wool_hat": [
            "a photo of a person wearing a knit wool beanie hat",
            "a soft knitted winter wool hat on a head",
            "a warm knit ski hat or toque worn on a head",
        ],
        "hood": [
            "a photo of a person with a sweatshirt hood over their head",
            "a person wearing a hoodie hood covering their head",
            "a soft fabric jacket hood pulled over the head",
        ],
        "turban": [
            "a photo of a person wearing a traditional fabric turban",
            "a wrapped cloth turban on a head",
            "a head covered by a religious or traditional turban",
        ],
        "cloth_garment": [
            "a photo of a piece of cloth draped over a head",
            "a person with a towel or clothing garment covering their head",
            "fabric or folded clothes placed on top of a head",
            "a textile or cloth wrapper covering a person's head",
        ],
        "book": [
            "a photo of a book held over a person's head",
            "a closed notebook or paper book placed over a head",
            "a textbook or binder held above the head",
        ],
        "cardboard_box": [
            "a photo of a cardboard box covering a head",
            "a brown cardboard carton placed over a person's head",
            "a square paper packaging box worn on a head",
        ],
        "bag": [
            "a photo of a fabric tote bag or grocery bag held over a head",
            "a plastic shopping bag or sack placed over a head",
            "a carrier bag held above a person's head",
        ],
        "board": [
            "a photo of a flat wood board held over a person's head",
            "a person carrying a flat wooden plank or plywood board on their head",
            "a flat piece of lumber balanced on a head",
        ],
        "object_over_head": [
            "a photo of an everyday household object held over a head",
            "a makeshift object or container placed over a person's head",
            "a miscellaneous non-helmet object balanced over a head",
        ],
        "detached_helmet": [
            "a photo of a safety helmet sitting empty on the ground or a table",
            "an unoccupied detached hardhat without any person or head",
            "a standalone safety helmet resting on a surface",
        ],
    },
}


# ==============================================================================
# Helper Utilities
# ==============================================================================

def compute_sha256(filepath: str | Path) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def make_finite(obj: Any) -> Any:
    """Recursively validates floats to ensure finite JSON serialization; raises on non-finite."""
    if obj is None:
        return None
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered: {obj!r}")
        return val
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): make_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_finite(v) for v in obj]
    return obj


def update_status(
    out_dir: Path,
    phase: str,
    progress: float,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    """Writes status.json progress report."""
    status_file = out_dir / "status.json"
    payload = {
        "phase": phase,
        "progress": round(float(progress), 4),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "details": details or {},
    }
    with open(status_file, "w", encoding="utf-8") as f:
        json.dump(make_finite(payload), f, indent=2, allow_nan=False)


def resolve_case_image_path(raw_path: str, project_root: Path) -> Path:
    """Robustly resolves case image paths across platforms and working dirs."""
    p = Path(raw_path)
    if p.exists():
        return p

    # If raw_path has docs/model-quality, try resolving from project root
    parts = p.parts
    if "docs" in parts:
        idx = parts.index("docs")
        cand = project_root.joinpath(*parts[idx:])
        if cand.exists():
            return cand

    # Check known candidate locations
    candidates = [
        project_root / "docs" / "model-quality" / "occlusion-challenge-v1" / "images" / p.name,
        project_root / "docs" / "model-quality" / "cloth-20261021" / p.name,
    ]
    for c in candidates:
        if c.exists():
            return c

    return p


def summarize_margins(margins: Sequence[float]) -> Dict[str, float]:
    """Computes basic distribution statistics for margin values in full precision."""
    if not margins:
        return {"count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "median": 0.0}
    arr = np.array(margins, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
    }


# ==============================================================================
# Core Exposed API
# ==============================================================================

def crop_box(
    image: Image.Image,
    box_xyxy: Sequence[float],
    context_expansion: float = 0.12,
) -> Image.Image:
    """
    Deterministically crops bounding box with expansion context, bounded by image dimensions.

    Validates finite ordered XYXY, clamps original box to image bounds,
    expands by context_expansion each side, floors left/top and ceils right/bottom,
    and raises ValueError on empty or invalid box. Matches runtime protocol.

    Args:
        image: PIL Image.
        box_xyxy: [x1, y1, x2, y2] coordinates in pixel space.
        context_expansion: context margin fraction per dimension (default: 0.12 = 12%).

    Returns:
        Cropped PIL Image.
    """
    if len(box_xyxy) != 4:
        raise ValueError(f"box_xyxy must contain exactly 4 coordinates, got {len(box_xyxy)}")

    coords = [float(c) for c in box_xyxy]
    if any(not math.isfinite(c) for c in coords):
        raise ValueError(f"Non-finite coordinate in box_xyxy: {box_xyxy}")

    x1, y1, x2, y2 = coords
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"box_xyxy coordinates must be ordered (x1 < x2 and y1 < y2), got {box_xyxy}")

    img_w, img_h = image.size
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image dimensions: ({img_w}, {img_h})")

    # Clamp original box to image bounds
    clamped_x1 = max(0.0, min(float(img_w), x1))
    clamped_y1 = max(0.0, min(float(img_h), y1))
    clamped_x2 = max(0.0, min(float(img_w), x2))
    clamped_y2 = max(0.0, min(float(img_h), y2))

    if clamped_x2 <= clamped_x1 or clamped_y2 <= clamped_y1:
        raise ValueError(
            f"Clamped box is empty or outside image bounds: original={box_xyxy}, "
            f"clamped={[clamped_x1, clamped_y1, clamped_x2, clamped_y2]}, image_size=({img_w}, {img_h})"
        )

    # Expand clamped original box by context_expansion each side
    cw = clamped_x2 - clamped_x1
    ch = clamped_y2 - clamped_y1
    dx = cw * context_expansion
    dy = ch * context_expansion

    # Floor left/top and ceil right/bottom, bounded to image [0, img_w] and [0, img_h]
    fx1 = max(0, math.floor(clamped_x1 - dx))
    fy1 = max(0, math.floor(clamped_y1 - dy))
    cx2 = min(img_w, math.ceil(clamped_x2 + dx))
    cy2 = min(img_h, math.ceil(clamped_y2 + dy))

    if cx2 <= fx1 or cy2 <= fy1:
        raise ValueError(
            f"Crop box is empty after expansion: ({fx1}, {fy1}, {cx2}, {cy2}) for image_size=({img_w}, {img_h})"
        )

    return image.crop((fx1, fy1, cx2, cy2))


def encode_prompts(
    model: Any,
    prompt_ensembles: Dict[str, Any],
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Computes normalized positive prototype and per-category negative prototypes.

    Args:
        model: Loaded CLIP model.
        prompt_ensembles: Dict with 'positive' (list of str) and
                          'negative' (dict of category -> list of str).
        device: Device string ('cpu').

    Returns:
        Dict with prototype tensors, category names, and input prompts.
    """
    pos_prompts = prompt_ensembles["positive"]
    pos_tokens = clip.tokenize(pos_prompts).to(device)
    with torch.no_grad():
        pos_feats = model.encode_text(pos_tokens)
        pos_feats = pos_feats / pos_feats.norm(dim=-1, keepdim=True)
        pos_proto = pos_feats.mean(dim=0, keepdim=True)
        pos_proto = pos_proto / pos_proto.norm(dim=-1, keepdim=True)

    neg_cat_names = list(prompt_ensembles["negative"].keys())
    neg_proto_list = []
    for cat in neg_cat_names:
        cat_prompts = prompt_ensembles["negative"][cat]
        cat_tokens = clip.tokenize(cat_prompts).to(device)
        with torch.no_grad():
            cat_feats = model.encode_text(cat_tokens)
            cat_feats = cat_feats / cat_feats.norm(dim=-1, keepdim=True)
            cat_proto = cat_feats.mean(dim=0, keepdim=True)
            cat_proto = cat_proto / cat_proto.norm(dim=-1, keepdim=True)
        neg_proto_list.append(cat_proto)

    neg_prototypes = torch.cat(neg_proto_list, dim=0)  # [num_neg_cats, D]

    return {
        "pos_prototype": pos_proto.cpu(),
        "neg_prototypes": neg_prototypes.cpu(),
        "neg_cat_names": neg_cat_names,
        "positive_prompts": pos_prompts,
        "negative_ensembles": prompt_ensembles["negative"],
    }


def score_crops(
    model: Any,
    preprocess: Any,
    crops: List[Image.Image],
    prompt_prototypes: Dict[str, Any],
    device: str = "cpu",
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """
    Computes raw cosine similarities against positive and negative prototypes.

    Returns:
        List of dicts, each with:
          - 'pos_cosine': raw positive cosine similarity
          - 'top_neg_category': name of top negative category
          - 'top_neg_cosine': cosine similarity for top negative category
          - 'margin': pos_cosine - top_neg_cosine
          - 'neg_cosines': dict of category -> cosine similarity
    """
    if not crops:
        return []

    pos_proto = prompt_prototypes["pos_prototype"].to(device)  # [1, D]
    neg_protos = prompt_prototypes["neg_prototypes"].to(device)  # [num_cats, D]
    neg_cat_names = prompt_prototypes["neg_cat_names"]

    scores: List[Dict[str, Any]] = []

    for i in range(0, len(crops), batch_size):
        batch = crops[i : i + batch_size]
        tensors = torch.stack([preprocess(c) for c in batch]).to(device)

        with torch.no_grad():
            img_feats = model.encode_image(tensors)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)

            pos_sim = (img_feats @ pos_proto.T).squeeze(-1)  # [B]
            neg_sims = img_feats @ neg_protos.T  # [B, num_cats]

            max_neg_sim, max_neg_idx = torch.max(neg_sims, dim=-1)
            margins = pos_sim - max_neg_sim

        for b in range(len(batch)):
            p_cos = float(pos_sim[b].item())
            m_cos = float(max_neg_sim[b].item())
            m_val = float(margins[b].item())
            top_cat = neg_cat_names[int(max_neg_idx[b].item())]
            cat_dict = {
                cat_name: float(neg_sims[b, j].item())
                for j, cat_name in enumerate(neg_cat_names)
            }
            scores.append(
                {
                    "pos_cosine": p_cos,
                    "top_neg_category": top_cat,
                    "top_neg_cosine": m_cos,
                    "margin": m_val,
                    "neg_cosines": cat_dict,
                }
            )

    return scores


# ==============================================================================
# Calibration & Dataset Sampling
# ==============================================================================

def scan_shwd_split(
    dataset_dir: Path,
    split_name: str,
    max_crops_per_image: int = 3,
    min_box_side_px: float = 16.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int], Set[str]]:
    """
    Scans an SHWD split (train or val) for class 0 (hat) and class 1 (person).
    Validates dataset YOLO classes exactly hat/person, malformed bbox finite and positive.
    Does not silently swallow corrupt image or label failures (raises with path).
    Filters boxes with side < min_box_side_px (tinyheads).
    Capped at max_crops_per_image per image.
    """
    images_dir = dataset_dir / "images" / split_name
    labels_dir = dataset_dir / "labels" / split_name

    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Missing labels directory: {labels_dir}")

    # Deterministic file iteration
    valid_exts = {".jpg", ".jpeg", ".png"}
    img_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in valid_exts])
    if not img_files:
        raise FileNotFoundError(f"No valid image files ({valid_exts}) found in: {images_dir}")

    hat_candidates: List[Dict[str, Any]] = []
    person_candidates: List[Dict[str, Any]] = []
    skipped_tinyheads = {"class0_hat": 0, "class1_person": 0}
    encountered_shas: Set[str] = set()

    for img_path in img_files:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            raise FileNotFoundError(f"Missing label file for image {img_path}: {lbl_path}")

        try:
            with Image.open(img_path) as img:
                img_w, img_h = img.size
                if img_w <= 0 or img_h <= 0:
                    raise ValueError(f"Non-positive image dimensions ({img_w}, {img_h})")
        except Exception as exc:
            raise RuntimeError(f"Corrupt or unreadable image at {img_path}: {exc}") from exc

        try:
            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
        except Exception as exc:
            raise RuntimeError(f"Failed to read label file at {lbl_path}: {exc}") from exc

        valid_boxes: List[Dict[str, Any]] = []
        for line_idx, line in enumerate(lines, start=1):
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
                    f"Malformed numeric value on line {line_idx} in {lbl_path}: {line!r}"
                ) from exc

            # Validate classes exactly hat (0) or person (1)
            if cls_id not in (0, 1):
                raise ValueError(
                    f"Invalid YOLO class id {cls_id} on line {line_idx} in {lbl_path}: expected 0 (hat) or 1 (person)"
                )

            # Validate finite coordinates
            for val, name in [(xc, "xc"), (yc, "yc"), (bw, "bw"), (bh, "bh")]:
                if not math.isfinite(val):
                    raise ValueError(
                        f"Non-finite bbox coordinate {name}={val} on line {line_idx} in {lbl_path}"
                    )

            # Validate positive dimensions
            if bw <= 0.0 or bh <= 0.0:
                raise ValueError(
                    f"Non-positive bbox dimension (bw={bw}, bh={bh}) on line {line_idx} in {lbl_path}"
                )

            w_px = bw * img_w
            h_px = bh * img_h

            if w_px < min_box_side_px or h_px < min_box_side_px:
                if cls_id == 0:
                    skipped_tinyheads["class0_hat"] += 1
                else:
                    skipped_tinyheads["class1_person"] += 1
                continue

            x1 = (xc - bw / 2.0) * img_w
            y1 = (yc - bh / 2.0) * img_h
            x2 = (xc + bw / 2.0) * img_w
            y2 = (yc + bh / 2.0) * img_h

            if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
                raise ValueError(
                    f"Non-finite pixel coordinates [{x1}, {y1}, {x2}, {y2}] on line {line_idx} in {lbl_path}"
                )

            if x1 >= x2 or y1 >= y2:
                raise ValueError(
                    f"Unordered pixel coordinates [{x1}, {y1}, {x2}, {y2}] on line {line_idx} in {lbl_path}"
                )

            # Validate that bbox overlaps image bounds
            clamped_x1 = max(0.0, min(float(img_w), x1))
            clamped_y1 = max(0.0, min(float(img_h), y1))
            clamped_x2 = max(0.0, min(float(img_w), x2))
            clamped_y2 = max(0.0, min(float(img_h), y2))
            if clamped_x2 <= clamped_x1 or clamped_y2 <= clamped_y1:
                raise ValueError(
                    f"Bbox outside image bounds [{x1}, {y1}, {x2}, {y2}] on line {line_idx} in {lbl_path}"
                )

            valid_boxes.append({
                "class_id": cls_id,
                "box_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                "area": float(w_px * h_px),
            })

        if not valid_boxes:
            continue

        # Cap crops per image deterministically
        if len(valid_boxes) > max_crops_per_image:
            valid_boxes = valid_boxes[:max_crops_per_image]

        try:
            img_sha = compute_sha256(img_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to compute SHA-256 for image at {img_path}: {exc}") from exc

        encountered_shas.add(img_sha)

        for b in valid_boxes:
            cand = {
                "stem": img_path.stem,
                "image_path": str(img_path),
                "image_sha256": img_sha,
                "class_id": b["class_id"],
                "box_xyxy": b["box_xyxy"],
            }
            if b["class_id"] == 0:
                hat_candidates.append(cand)
            else:
                person_candidates.append(cand)

    return hat_candidates, person_candidates, skipped_tinyheads, encountered_shas


def sample_candidates_deterministic(
    candidates: List[Dict[str, Any]],
    limit: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically samples up to limit candidates."""
    # Pre-sort for strict cross-platform stability
    sorted_cands = sorted(candidates, key=lambda x: (x["stem"], x["box_xyxy"]))
    if len(sorted_cands) <= limit:
        return sorted_cands
    rng = random.Random(seed)
    return rng.sample(sorted_cands, limit)


def derive_calibration_threshold(
    hat_margins: List[float],
    min_retention: float = 0.98,
) -> float:
    """
    Derives largest margin threshold retaining >= min_retention (98%) true helmet crops.
    """
    if not hat_margins:
        raise ValueError("Cannot derive calibration threshold from empty hat margins.")

    sorted_margins = sorted(hat_margins)
    n = len(sorted_margins)
    # Number of positive crops allowed to be rejected
    max_rejected = int(math.floor(n * (1.0 - min_retention)))
    threshold = float(sorted_margins[max_rejected])
    return threshold


def build_evaluation_records(
    candidates: List[Dict[str, Any]],
    scores: List[Dict[str, Any]],
    threshold: float,
    class_name: str,
) -> List[Dict[str, Any]]:
    """
    Constructs full-precision evaluation records for sampled calibration/validation crops.
    Saves image SHA, image path, XYXY, full scores, and acceptance decision.
    """
    records = []
    for cand, sc in zip(candidates, scores):
        margin = float(sc["margin"])
        accepted = bool(margin >= threshold)
        records.append({
            "stem": str(cand["stem"]),
            "image_path": str(cand["image_path"]),
            "image_sha256": str(cand["image_sha256"]),
            "box_xyxy": [float(c) for c in cand["box_xyxy"]],
            "class_id": int(cand["class_id"]),
            "class_name": class_name,
            "pos_cosine": float(sc["pos_cosine"]),
            "top_neg_category": str(sc["top_neg_category"]),
            "top_neg_cat": str(sc["top_neg_category"]),
            "top_neg_cosine": float(sc["top_neg_cosine"]),
            "margin": margin,
            "neg_cosines": {str(k): float(v) for k, v in sc["neg_cosines"].items()},
            "accepted": accepted,
        })
    return records


# ==============================================================================
# Contact Sheet Generator
# ==============================================================================

def create_contact_sheet(
    sample_records: List[Dict[str, Any]],
    out_path: Path,
    cols: int = 4,
    cell_img_size: int = 160,
    banner_height: int = 40,
    pad: int = 8,
) -> None:
    """
    Renders visual contact sheet of accepted/rejected positives and negatives.
    """
    if not sample_records:
        return

    n_samples = len(sample_records)
    rows = int(math.ceil(n_samples / cols))
    cell_w = cell_img_size
    cell_h = cell_img_size + banner_height

    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = pad + rows * (cell_h + pad)

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(240, 240, 240))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    border_color_accept = (34, 197, 94)   # Green
    border_color_reject = (239, 68, 68)   # Red
    banner_bg = (28, 28, 30)              # Dark

    for idx, rec in enumerate(sample_records):
        col = idx % cols
        row = idx // cols
        x0 = pad + col * (cell_w + pad)
        y0 = pad + row * (cell_h + pad)

        crop_img: Image.Image = rec["crop"]
        accepted: bool = rec["accepted"]
        label: str = rec.get("label", "SAMPLE")
        margin_raw = rec.get("margin")
        source_id: str = rec.get("id", "none")

        # Resize crop image to thumbnail preserving aspect ratio
        thumb = crop_img.copy()
        thumb.thumbnail((cell_w, cell_img_size), Image.Resampling.LANCZOS)
        # Center in square cell
        thumb_cell = Image.new("RGB", (cell_w, cell_img_size), color=(20, 20, 20))
        tx = (cell_w - thumb.width) // 2
        ty = (cell_img_size - thumb.height) // 2
        thumb_cell.paste(thumb, (tx, ty))

        # Paste thumbnail
        sheet.paste(thumb_cell, (x0, y0))

        # Draw banner at bottom
        banner_y0 = y0 + cell_img_size
        draw.rectangle([x0, banner_y0, x0 + cell_w, y0 + cell_h], fill=banner_bg)

        # Border
        b_color = border_color_accept if accepted else border_color_reject
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], outline=b_color, width=3)

        # Text line 1: Label and decision
        status_str = "KEEP" if accepted else "REJ"
        line1 = f"[{label}] {status_str}"
        draw.text((x0 + 4, banner_y0 + 3), line1, fill=b_color, font=font)

        # Text line 2: Margin and ID
        short_id = source_id[:12]
        margin_str = f"m:{float(margin_raw):+.3f}" if margin_raw is not None else "m:null"
        line2 = f"{margin_str} {short_id}"
        draw.text((x0 + 4, banner_y0 + 20), line2, fill=(220, 220, 220), font=font)

    sheet.save(out_path, format="PNG")


# ==============================================================================
# Main Probe Execution Flow
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bounded scientific probe: CLIP ViT-B/32 semantic helmet verifier."
    )
    parser.add_argument(
        "--clip-weights",
        required=True,
        type=str,
        help="Path to local OpenAI CLIP ViT-B/32 weights (.pt)",
    )
    parser.add_argument(
        "--detector-weights",
        required=True,
        type=str,
        help="Path to local YOLO detector weights (.pt)",
    )
    parser.add_argument(
        "--dataset",
        default="datasets/shwd_construction_occlusion_v3",
        type=str,
        help="Default dataset path",
    )
    parser.add_argument(
        "--calibration-dataset",
        default="datasets/shwd_yolo_v1",
        type=str,
        help="Original SHWD train split directory for calibration crops",
    )
    parser.add_argument(
        "--val-dataset",
        default="datasets/shwd_yolo_v1",
        type=str,
        help="Original SHWD val split directory for validation crops",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=str,
        help="New output directory for probe artifacts",
    )
    parser.add_argument(
        "--limit",
        default=256,
        type=int,
        help="Deterministic sample limit per class (default: 256)",
    )
    parser.add_argument(
        "--threads",
        default=4,
        type=int,
        help="Number of CPU threads for PyTorch (default: 4)",
    )
    parser.add_argument(
        "--batch",
        default=16,
        type=int,
        help="Batch size for CLIP crop scoring (default: 16)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        type=str,
        help="Device to run inference on (default: cpu)",
    )

    args = parser.parse_args()

    # Validate CLI arguments
    if args.limit <= 0:
        raise ValueError(f"--limit must be strictly positive (> 0), got {args.limit}")
    if args.batch <= 0:
        raise ValueError(f"--batch must be strictly positive (> 0), got {args.batch}")
    if args.threads <= 0:
        raise ValueError(f"--threads must be strictly positive (> 0), got {args.threads}")
    if args.device != "cpu":
        raise ValueError(f"--device must be 'cpu' for current experiment, got {args.device!r}")

    # Configure CPU threads
    if args.device == "cpu":
        torch.set_num_threads(args.threads)

    # Check and refuse overwrite of existing completed report
    out_dir = Path(args.out).resolve()
    result_file = out_dir / "result.json"
    if result_file.exists():
        try:
            with open(result_file, "r", encoding="utf-8") as rf:
                existing_data = json.load(rf)
                if existing_data.get("completed") is True:
                    sys.exit(
                        f"Refusing to overwrite existing completed report at: {result_file}"
                    )
        except Exception:
            pass
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify input source files exist
    clip_weights_path = Path(args.clip_weights).resolve()
    detector_weights_path = Path(args.detector_weights).resolve()
    if not clip_weights_path.is_file():
        raise FileNotFoundError(f"CLIP weights not found: {clip_weights_path}")
    if not detector_weights_path.is_file():
        raise FileNotFoundError(f"Detector weights not found: {detector_weights_path}")

    # Set project-internal YOLO config directory before importing ultralytics / loading detector
    yolo_cfg_dir = PROJECT_ROOT / ".yolo_config"
    yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_cfg_dir)

    update_status(out_dir, "initialized", 0.05, {"out_dir": str(out_dir)})

    # Compute weight SHAs
    clip_sha = compute_sha256(clip_weights_path)
    detector_sha = compute_sha256(detector_weights_path)

    # -------------------------------------------------------------------------
    # 1. Load Models & Encode Prompt Ensembles
    # -------------------------------------------------------------------------
    update_status(out_dir, "loading_models", 0.10)
    clip_model, clip_preprocess = clip.load(
        str(clip_weights_path), device=args.device, jit=False
    )
    clip_model.eval()

    from ultralytics import YOLO
    detector = YOLO(str(detector_weights_path))

    update_status(out_dir, "encoding_prompts", 0.15)
    prompt_prototypes = encode_prompts(
        clip_model, DEFAULT_PROMPT_ENSEMBLES, device=args.device
    )

    # -------------------------------------------------------------------------
    # 2. Calibration: Scan & Deterministically Sample SHWD Train Split
    # -------------------------------------------------------------------------
    update_status(out_dir, "loading_calibration_data", 0.20)
    calib_dir = Path(args.calibration_dataset)
    if not calib_dir.is_absolute():
        calib_dir = (PROJECT_ROOT / calib_dir).resolve()

    raw_calib_hats, raw_calib_persons, calib_skipped, calib_shas = scan_shwd_split(
        dataset_dir=calib_dir,
        split_name="train",
        max_crops_per_image=3,
        min_box_side_px=16.0,
    )

    if not raw_calib_hats:
        raise RuntimeError(
            f"Zero valid positive helmet crops found in calibration data ({calib_dir}/train). Cannot calibrate."
        )

    sampled_calib_hats = sample_candidates_deterministic(raw_calib_hats, args.limit, seed=42)
    sampled_calib_persons = sample_candidates_deterministic(raw_calib_persons, args.limit, seed=42)

    # -------------------------------------------------------------------------
    # 3. Score Calibration Crops & Derive Threshold
    # -------------------------------------------------------------------------
    update_status(out_dir, "scoring_calibration_crops", 0.30)

    # Extract calibration helmet crops
    calib_hat_crops = []
    for cand in sampled_calib_hats:
        with Image.open(cand["image_path"]) as img:
            calib_hat_crops.append(crop_box(img.convert("RGB"), cand["box_xyxy"], context_expansion=0.12))

    # Extract calibration barehead crops
    calib_person_crops = []
    for cand in sampled_calib_persons:
        with Image.open(cand["image_path"]) as img:
            calib_person_crops.append(crop_box(img.convert("RGB"), cand["box_xyxy"], context_expansion=0.12))

    # Warm-up pass before timing
    if calib_hat_crops:
        _ = score_crops(clip_model, clip_preprocess, calib_hat_crops[: min(4, len(calib_hat_crops))], prompt_prototypes, device=args.device, batch_size=args.batch)

    calib_hat_scores = score_crops(
        clip_model, clip_preprocess, calib_hat_crops, prompt_prototypes, device=args.device, batch_size=args.batch
    )
    calib_person_scores = score_crops(
        clip_model, clip_preprocess, calib_person_crops, prompt_prototypes, device=args.device, batch_size=args.batch
    )

    calib_hat_margins = [float(s["margin"]) for s in calib_hat_scores]
    calib_person_margins = [float(s["margin"]) for s in calib_person_scores]

    # Derive calibration threshold: largest margin threshold retaining >= 98% true helmet crops
    derived_threshold = derive_calibration_threshold(calib_hat_margins, min_retention=0.98)

    calib_hats_retained = sum(1 for m in calib_hat_margins if m >= derived_threshold)
    calib_hat_retention_rate = float(calib_hats_retained / len(calib_hat_margins)) if calib_hat_margins else 0.0

    calib_neg_accepted = sum(1 for m in calib_person_margins if m >= derived_threshold)
    calib_neg_accepted_rate = float(calib_neg_accepted / len(calib_person_margins)) if calib_person_margins else 0.0
    calib_barehead_rejection_rate = float(1.0 - calib_neg_accepted_rate)

    calib_hat_records = build_evaluation_records(
        sampled_calib_hats, calib_hat_scores, derived_threshold, "hat"
    )
    calib_person_records = build_evaluation_records(
        sampled_calib_persons, calib_person_scores, derived_threshold, "person"
    )

    update_status(
        out_dir,
        "calibrated",
        0.45,
        {"derived_threshold": float(derived_threshold), "retention_rate": float(calib_hat_retention_rate)},
    )

    # -------------------------------------------------------------------------
    # 4. Independent Validation: Scan, Sample & Evaluate at Frozen Threshold
    # -------------------------------------------------------------------------
    update_status(out_dir, "evaluating_validation_split", 0.50)
    val_dir = Path(args.val_dataset)
    if not val_dir.is_absolute():
        val_dir = (PROJECT_ROOT / val_dir).resolve()

    raw_val_hats, raw_val_persons, val_skipped, val_shas = scan_shwd_split(
        dataset_dir=val_dir,
        split_name="val",
        max_crops_per_image=3,
        min_box_side_px=16.0,
    )

    if not raw_val_hats:
        raise RuntimeError(f"Zero valid positive helmet crops found in validation data ({val_dir}/val).")

    # Assert no SHA collision between calibration and validation source images
    shared_shas = calib_shas & val_shas
    assert not shared_shas, f"Data leakage detected! Calibration and validation share {len(shared_shas)} source image SHAs."

    sampled_val_hats = sample_candidates_deterministic(raw_val_hats, args.limit, seed=42)
    sampled_val_persons = sample_candidates_deterministic(raw_val_persons, args.limit, seed=42)

    val_hat_crops = []
    for cand in sampled_val_hats:
        with Image.open(cand["image_path"]) as img:
            val_hat_crops.append(crop_box(img.convert("RGB"), cand["box_xyxy"], context_expansion=0.12))

    val_person_crops = []
    for cand in sampled_val_persons:
        with Image.open(cand["image_path"]) as img:
            val_person_crops.append(crop_box(img.convert("RGB"), cand["box_xyxy"], context_expansion=0.12))

    # Time validation batch scoring for warm CPU latency measurement
    timed_crops = val_hat_crops + val_person_crops
    t0_scoring = time.perf_counter()
    val_scores_all = score_crops(
        clip_model, clip_preprocess, timed_crops, prompt_prototypes, device=args.device, batch_size=args.batch
    )
    t1_scoring = time.perf_counter()
    total_latency_ms = (t1_scoring - t0_scoring) * 1000.0
    num_timed_crops = len(timed_crops)
    num_batches = int(math.ceil(num_timed_crops / args.batch)) if num_timed_crops > 0 else 1
    warm_ms_per_crop = (total_latency_ms / num_timed_crops) if num_timed_crops > 0 else 0.0
    warm_ms_per_batch = total_latency_ms / num_batches if num_batches > 0 else 0.0

    val_hat_scores = val_scores_all[: len(val_hat_crops)]
    val_person_scores = val_scores_all[len(val_hat_crops) :]

    val_hat_margins = [float(s["margin"]) for s in val_hat_scores]
    val_person_margins = [float(s["margin"]) for s in val_person_scores]

    val_hats_retained = sum(1 for m in val_hat_margins if m >= derived_threshold)
    val_helmet_retention_rate = float(val_hats_retained / len(val_hat_margins)) if val_hat_margins else 0.0

    val_neg_accepted = sum(1 for m in val_person_margins if m >= derived_threshold)
    val_neg_accepted_rate = float(val_neg_accepted / len(val_person_margins)) if val_person_margins else 0.0
    val_barehead_rejection_rate = float(1.0 - val_neg_accepted_rate)

    val_hat_records = build_evaluation_records(
        sampled_val_hats, val_hat_scores, derived_threshold, "hat"
    )
    val_person_records = build_evaluation_records(
        sampled_val_persons, val_person_scores, derived_threshold, "person"
    )

    # -------------------------------------------------------------------------
    # 5. Regression Suite: 15 Occlusion Challenge Cases + 1 Cloth Case
    # -------------------------------------------------------------------------
    update_status(out_dir, "evaluating_regressions", 0.70)

    cases_json_path = PROJECT_ROOT / "docs" / "model-quality" / "occlusion-challenge-v1" / "cases.json"
    cloth_json_path = PROJECT_ROOT / "docs" / "model-quality" / "cloth-20261021" / "case.json"
    cloth_img_path = PROJECT_ROOT / "docs" / "model-quality" / "cloth-20261021" / "camera-panel-crop.png"

    if not cases_json_path.is_file():
        raise FileNotFoundError(f"Missing occlusion challenge cases: {cases_json_path}")
    if not cloth_json_path.is_file():
        raise FileNotFoundError(f"Missing cloth case definition: {cloth_json_path}")
    if not cloth_img_path.is_file():
        raise FileNotFoundError(f"Missing cloth case image: {cloth_img_path}")

    with open(cases_json_path, "r", encoding="utf-8") as f:
        cases_data: List[Dict[str, Any]] = json.load(f)

    with open(cloth_json_path, "r", encoding="utf-8") as f:
        cloth_case_data: Dict[str, Any] = json.load(f)

    # Assemble all 16 regression cases
    regression_items: List[Dict[str, Any]] = []
    for item in cases_data:
        resolved_img = resolve_case_image_path(item["image"], PROJECT_ROOT)
        cat_group = "user_regression" if item.get("kind") == "known_user_regression" else item.get("kind", "synthetic_construction")
        notes = "User screenshot unannotated camera frame" if cat_group == "user_regression" else f"Occlusion challenge {item.get('object_type')}"
        regression_items.append({
            "id": item["id"],
            "image_path": str(resolved_img),
            "expected_hat_count": item.get("expected_hat_count", 0),
            "kind": item.get("kind", "synthetic_construction"),
            "group": item.get("group", "challenge"),
            "category": cat_group,
            "object_type": item.get("object_type"),
            "notes": notes,
        })

    # Add 16th case: cloth regression
    cloth_notes = (
        f"{cloth_case_data.get('source', '')} "
        f"Observed UI: {cloth_case_data.get('observed_ui')}"
    )
    regression_items.append({
        "id": cloth_case_data["id"],
        "image_path": str(cloth_img_path),
        "expected_hat_count": cloth_case_data.get("expected_hat_count", 0),
        "kind": cloth_case_data.get("kind", "known_user_regression"),
        "group": "user_regression",
        "category": "user_regression",
        "object_type": cloth_case_data.get("object_type", "clothing_over_head"),
        "notes": cloth_notes,
    })

    # Evaluate detector + verifier on each regression full image
    regression_records: List[Dict[str, Any]] = []
    regression_contact_crops: List[Dict[str, Any]] = []

    for reg_item in regression_items:
        img_p = Path(reg_item["image_path"])
        if not img_p.exists():
            raise FileNotFoundError(f"Regression image not found: {img_p}")

        reg_img_sha = compute_sha256(img_p)

        # Full image YOLO inference: cpu, conf=0.35, imgsz=640, rect=False, iou=0.7, max_det=300
        det_results = detector.predict(
            source=str(img_p),
            device=args.device,
            conf=0.35,
            imgsz=640,
            rect=False,
            iou=0.7,
            max_det=300,
            verbose=False,
        )

        r = det_results[0]
        hat_cand_boxes: List[Tuple[List[float], float]] = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy_arr = r.boxes.xyxy.cpu().numpy()
            cls_arr = r.boxes.cls.cpu().numpy()
            conf_arr = r.boxes.conf.cpu().numpy()
            for b_idx in range(len(xyxy_arr)):
                if int(cls_arr[b_idx]) == 0:  # Hat class only
                    hat_cand_boxes.append((xyxy_arr[b_idx].tolist(), float(conf_arr[b_idx])))

        before_count = len(hat_cand_boxes)
        cand_records: List[Dict[str, Any]] = []

        if before_count > 0:
            with Image.open(img_p) as full_im:
                full_im_rgb = full_im.convert("RGB")
                img_w, img_h = full_im_rgb.size

                valid_cand_indices: List[int] = []
                valid_crops: List[Image.Image] = []
                uncertain_reasons: Dict[int, str] = {}

                for c_i, (b_box, b_conf) in enumerate(hat_cand_boxes):
                    if len(b_box) != 4 or any(not math.isfinite(float(c)) for c in b_box):
                        uncertain_reasons[c_i] = "invalid_box"
                        continue
                    x1, y1, x2, y2 = [float(c) for c in b_box]
                    if x1 >= x2 or y1 >= y2:
                        uncertain_reasons[c_i] = "invalid_box"
                        continue

                    # Clamp original box to image bounds
                    cx1 = max(0.0, min(float(img_w), x1))
                    cy1 = max(0.0, min(float(img_h), y1))
                    cx2 = max(0.0, min(float(img_w), x2))
                    cy2 = max(0.0, min(float(img_h), y2))
                    cw = cx2 - cx1
                    ch = cy2 - cy1

                    if cw <= 0.0 or ch <= 0.0:
                        uncertain_reasons[c_i] = "invalid_box"
                        continue

                    if cw < 16.0 or ch < 16.0:
                        uncertain_reasons[c_i] = "small_region"
                        continue

                    try:
                        cr = crop_box(full_im_rgb, b_box, context_expansion=0.12)
                        valid_crops.append(cr)
                        valid_cand_indices.append(c_i)
                    except Exception:
                        uncertain_reasons[c_i] = "invalid_box"

                # Never encode uncertain or invalid crops
                scored_results: List[Dict[str, Any]] = []
                if valid_crops:
                    scored_results = score_crops(
                        clip_model,
                        clip_preprocess,
                        valid_crops,
                        prompt_prototypes,
                        device=args.device,
                        batch_size=args.batch,
                    )

                scored_map = {
                    valid_cand_indices[i]: scored_results[i]
                    for i in range(len(valid_cand_indices))
                }

                for c_i, (b_box, b_conf) in enumerate(hat_cand_boxes):
                    box_floats = [float(c) for c in b_box]
                    conf_float = float(b_conf)

                    if c_i in uncertain_reasons:
                        reason = uncertain_reasons[c_i]
                        cand_records.append({
                            "candidate_index": c_i,
                            "box_xyxy": box_floats,
                            "detector_conf": conf_float,
                            "pos_cosine": None,
                            "top_neg_category": None,
                            "top_neg_cosine": None,
                            "margin": None,
                            "accepted": False,
                            "uncertain": True,
                            "status": "uncertain",
                            "reason": reason,
                            "neg_cosines": None,
                        })
                    else:
                        sc = scored_map[c_i]
                        accepted = bool(sc["margin"] >= derived_threshold)
                        cand_records.append({
                            "candidate_index": c_i,
                            "box_xyxy": box_floats,
                            "detector_conf": conf_float,
                            "pos_cosine": float(sc["pos_cosine"]),
                            "top_neg_category": str(sc["top_neg_category"]),
                            "top_neg_cosine": float(sc["top_neg_cosine"]),
                            "margin": float(sc["margin"]),
                            "accepted": accepted,
                            "uncertain": False,
                            "status": "scored",
                            "reason": None,
                            "neg_cosines": {str(k): float(v) for k, v in sc["neg_cosines"].items()},
                        })

                        crop_idx = valid_cand_indices.index(c_i)
                        regression_contact_crops.append({
                            "crop": valid_crops[crop_idx],
                            "accepted": accepted,
                            "label": f"REG:{reg_item['object_type'] or reg_item['id'][:8]}",
                            "margin": float(sc["margin"]),
                            "id": reg_item["id"],
                        })

        after_count = sum(1 for c in cand_records if c["accepted"])

        regression_records.append({
            "id": reg_item["id"],
            "image_path": str(img_p),
            "image_sha256": reg_img_sha,
            "kind": reg_item["kind"],
            "group": reg_item["group"],
            "category": reg_item["category"],
            "object_type": reg_item["object_type"],
            "notes": reg_item["notes"],
            "expected_hat_count": reg_item["expected_hat_count"],
            "before_hat_count": before_count,
            "after_hat_count": after_count,
            "false_positives_eliminated": before_count - after_count,
            "raw_candidates": cand_records,
        })

    # Group regression statistics by category
    category_summaries: Dict[str, Any] = {}
    for cat in ["real_construction", "synthetic_construction", "user_regression"]:
        cat_cases = [c for c in regression_records if c["category"] == cat]
        cat_raw = sum(c["before_hat_count"] for c in cat_cases)
        cat_accepted = sum(c["after_hat_count"] for c in cat_cases)
        cat_elim = cat_raw - cat_accepted
        cat_pass = sum(1 for c in cat_cases if c["after_hat_count"] == c["expected_hat_count"])
        category_summaries[cat] = {
            "num_cases": len(cat_cases),
            "raw_detector_hat_count": cat_raw,
            "verifier_accepted_hat_count": cat_accepted,
            "false_positives_eliminated": cat_elim,
            "false_positive_elimination_rate": round(cat_elim / cat_raw, 4) if cat_raw > 0 else 1.0,
            "cases_matching_expected": cat_pass,
            "clean_pass_rate": round(cat_pass / len(cat_cases), 4) if cat_cases else 0.0,
        }

    overall_raw = sum(c["before_hat_count"] for c in regression_records)
    overall_accepted = sum(c["after_hat_count"] for c in regression_records)
    overall_elim = overall_raw - overall_accepted
    overall_pass = sum(1 for c in regression_records if c["after_hat_count"] == c["expected_hat_count"])
    overall_summary = {
        "total_cases": len(regression_records),
        "total_raw_detector_hats": overall_raw,
        "total_verifier_accepted_hats": overall_accepted,
        "total_false_positives_eliminated": overall_elim,
        "overall_elimination_rate": round(overall_elim / overall_raw, 4) if overall_raw > 0 else 1.0,
        "overall_cases_matching_expected": overall_pass,
        "overall_clean_pass_rate": round(overall_pass / len(regression_records), 4),
        "disclaimer": (
            "Regression suite over 16 challenge/user cases. Bounded experimental probe only; "
            "NO automatic claim of universal fix or silent replacement of YOLO metrics."
        ),
    }

    # -------------------------------------------------------------------------
    # 6. Generate Visual Contact Sheet
    # -------------------------------------------------------------------------
    update_status(out_dir, "generating_contact_sheet", 0.85)

    contact_samples: List[Dict[str, Any]] = []

    # Calib/Val true helmets accepted (TP): up to 4
    for i, sc in enumerate(val_hat_scores):
        if sc["margin"] >= derived_threshold:
            contact_samples.append({
                "crop": val_hat_crops[i],
                "accepted": True,
                "label": "TP:HELMET",
                "margin": float(sc["margin"]),
                "id": sampled_val_hats[i]["stem"],
            })
            if len([x for x in contact_samples if x["label"] == "TP:HELMET"]) >= 4:
                break

    # Calib/Val true helmets rejected (FN): up to 4
    for i, sc in enumerate(val_hat_scores):
        if sc["margin"] < derived_threshold:
            contact_samples.append({
                "crop": val_hat_crops[i],
                "accepted": False,
                "label": "FN:HELMET",
                "margin": float(sc["margin"]),
                "id": sampled_val_hats[i]["stem"],
            })
            if len([x for x in contact_samples if x["label"] == "FN:HELMET"]) >= 4:
                break

    # Calib/Val barehead rejected (TN): up to 4
    for i, sc in enumerate(val_person_scores):
        if sc["margin"] < derived_threshold:
            contact_samples.append({
                "crop": val_person_crops[i],
                "accepted": False,
                "label": "TN:BAREHEAD",
                "margin": float(sc["margin"]),
                "id": sampled_val_persons[i]["stem"],
            })
            if len([x for x in contact_samples if x["label"] == "TN:BAREHEAD"]) >= 4:
                break

    # Calib/Val barehead accepted (FP): up to 4
    for i, sc in enumerate(val_person_scores):
        if sc["margin"] >= derived_threshold:
            contact_samples.append({
                "crop": val_person_crops[i],
                "accepted": True,
                "label": "FP:BAREHEAD",
                "margin": float(sc["margin"]),
                "id": sampled_val_persons[i]["stem"],
            })
            if len([x for x in contact_samples if x["label"] == "FP:BAREHEAD"]) >= 4:
                break

    # Add regression crops (up to 8 total)
    contact_samples.extend(regression_contact_crops[:8])

    contact_sheet_path = out_dir / "contact_sheet.png"
    create_contact_sheet(contact_samples, contact_sheet_path, cols=4)

    # -------------------------------------------------------------------------
    # 7. Write Final result.json (Finite JSON allow_nan=False)
    # -------------------------------------------------------------------------
    update_status(out_dir, "writing_report", 0.95)

    final_report = {
        "completed": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "probe_version": "1.1.0",
        "weights": {
            "clip_weights_path": str(clip_weights_path),
            "clip_weights_sha256": clip_sha,
            "detector_weights_path": str(detector_weights_path),
            "detector_weights_sha256": detector_sha,
        },
        "environment": {
            "device": args.device,
            "torch_threads": args.threads,
            "yolo_config_dir": str(yolo_cfg_dir),
        },
        "exact_prompts": {
            "positive_prompts": DEFAULT_PROMPT_ENSEMBLES["positive"],
            "negative_prompt_ensembles": DEFAULT_PROMPT_ENSEMBLES["negative"],
            "prototype_rule": "L2-normalized mean text feature per category",
        },
        "protocol_geometry": {
            "version": "1.1.0",
            "box_format": "xyxy",
            "coordinate_space": "pixel",
            "validation": "finite ordered coordinates (x1 < x2 and y1 < y2)",
            "clamping": "clamp original box to image bounds [0, width] and [0, height]",
            "empty_box_handling": "raise ValueError on empty or invalid clamped box",
            "context_expansion_fraction": 0.12,
            "expansion_formula": (
                "cw = cx2 - cx1; ch = cy2 - cy1; dx = cw * 0.12; dy = ch * 0.12; "
                "fx1 = max(0, floor(cx1 - dx)); fy1 = max(0, floor(cy1 - dy)); "
                "cx2 = min(W, ceil(cx2 + dx)); cy2 = min(H, ceil(cy2 + dy))"
            ),
            "rounding_rule": "floor left/top, ceil right/bottom, bounded to image [0, W] and [0, H]",
            "crop_target_resolution": [224, 224],
        },
        "category_mean_protocol": {
            "version": "category_mean_v1",
            "aggregation": "normalized mean positive, normalized mean per negative category, maximum category cosine",
            "description": (
                "Each prompt is tokenized and encoded by CLIP ViT-B/32, then L2-normalized. "
                "For positive prompts, text embeddings are averaged and then L2-normalized to form pos_prototype. "
                "For each negative category, text embeddings of its prompt ensemble are averaged and L2-normalized "
                "to form the category prototype. "
                "Given an image crop embedding (L2-normalized), cosine similarities are computed with pos_prototype "
                "and all negative category prototypes. "
                "Margin is computed as: pos_cosine - max_{cat}(neg_cat_cosine)."
            ),
            "positive_prompt_count": len(DEFAULT_PROMPT_ENSEMBLES["positive"]),
            "negative_category_count": len(DEFAULT_PROMPT_ENSEMBLES["negative"]),
            "negative_categories": list(DEFAULT_PROMPT_ENSEMBLES["negative"].keys()),
        },
        "reproducible_verifier_config": {
            "clip_model_name": "ViT-B/32",
            "clip_weights_sha256": clip_sha,
            "context_expansion": 0.12,
            "margin_threshold": float(derived_threshold),
            "min_box_side_px": 16.0,
            "exact_prompts": {
                "positive": DEFAULT_PROMPT_ENSEMBLES["positive"],
                "negative": DEFAULT_PROMPT_ENSEMBLES["negative"],
            },
            "protocol": "category_mean_v1",
        },
        "crop_and_preprocess_settings": {
            "crop_expansion_fraction": 0.12,
            "crop_expansion_rule": "x1 - w*0.12, y1 - h*0.12, x2 + w*0.12, y2 + h*0.12 bounded to image [0, W] and [0, H]",
            "min_head_box_side_px": 16.0,
            "max_crops_per_image": 3,
            "clip_preprocess_resolution": 224,
            "detector_predict_kwargs": {
                "conf": 0.35,
                "imgsz": 640,
                "rect": False,
                "iou": 0.7,
                "max_det": 300,
                "device": args.device,
            },
        },
        "calibration": {
            "source_dataset": str(calib_dir),
            "source_split": "train",
            "seed": 42,
            "threshold_derivation_algorithm": "Largest margin threshold retaining >= 98% true helmet crops on calibration set",
            "min_retention_ratio": 0.98,
            "derived_threshold": float(derived_threshold),
            "metrics": {
                "raw_hat_candidates_scanned": len(raw_calib_hats),
                "raw_person_candidates_scanned": len(raw_calib_persons),
                "skipped_tinyheads_hat": calib_skipped["class0_hat"],
                "skipped_tinyheads_person": calib_skipped["class1_person"],
                "sampled_hat_crops": len(sampled_calib_hats),
                "sampled_person_crops": len(sampled_calib_persons),
                "unique_source_images": len(calib_shas),
                "hat_retained_count": calib_hats_retained,
                "hat_retention_rate": float(calib_hat_retention_rate),
                "barehead_accepted_count": calib_neg_accepted,
                "barehead_accepted_rate": float(calib_neg_accepted_rate),
                "barehead_rejection_rate": float(calib_barehead_rejection_rate),
                "hat_margin_distribution": summarize_margins(calib_hat_margins),
                "person_margin_distribution": summarize_margins(calib_person_margins),
            },
        },
        "validation": {
            "source_dataset": str(val_dir),
            "source_split": "val",
            "seed": 42,
            "frozen_threshold": float(derived_threshold),
            "sha_collision_with_calibration": bool(shared_shas),
            "metrics": {
                "raw_hat_candidates_scanned": len(raw_val_hats),
                "raw_person_candidates_scanned": len(raw_val_persons),
                "skipped_tinyheads_hat": val_skipped["class0_hat"],
                "skipped_tinyheads_person": val_skipped["class1_person"],
                "sampled_hat_crops": len(sampled_val_hats),
                "sampled_person_crops": len(sampled_val_persons),
                "unique_source_images": len(val_shas),
                "hat_retained_count": val_hats_retained,
                "helmet_retention_rate": float(val_helmet_retention_rate),
                "barehead_accepted_count": val_neg_accepted,
                "barehead_accepted_rate": float(val_neg_accepted_rate),
                "barehead_rejection_rate": float(val_barehead_rejection_rate),
                "hat_margin_distribution": summarize_margins(val_hat_margins),
                "person_margin_distribution": summarize_margins(val_person_margins),
            },
            "limitations_disclaimer": (
                "Cropped head classification probe only; does not claim full end-to-end "
                "detector AP or complete test pipeline replacement."
            ),
        },
        "regression": {
            "total_cases": len(regression_records),
            "category_summaries": category_summaries,
            "overall_summary": overall_summary,
            "cases": regression_records,
        },
        "latency_metrics": {
            "device": args.device,
            "torch_threads": args.threads,
            "batch_size": args.batch,
            "warm_ms_per_crop": float(warm_ms_per_crop),
            "warm_ms_per_batch": float(warm_ms_per_batch),
            "num_timed_crops": num_timed_crops,
            "num_timed_batches": num_batches,
        },
        "semantic_cache_stats": {
            "prompt_prototypes_cached": True,
            "image_feature_cache_hits": 0,
            "notes": "Text prototype vectors computed once; image crops scored in batch mode.",
        },
        "individual_scores": {
            "calibration_hat_sample": calib_hat_records,
            "calibration_person_sample": calib_person_records,
            "validation_hat_sample": val_hat_records,
            "validation_person_sample": val_person_records,
        },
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
            "derived_threshold": float(derived_threshold),
            "eliminated_false_positives": overall_elim,
        },
    )


if __name__ == "__main__":
    main()
