"""Offline candidate trainer for size-aware, multi-context head classifier.

Trained on V11 Train split only, class-by-size balanced across 6 strata with
multi-context views [0.0, 0.12, 0.25], and evaluated on natural Val crops.
Test rows in the manifest are strictly filtered out before opening any files.
No serving activation or active registry modification.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.helmet_verifier import EXPECTED_CLIP_SHA256, stream_sha256
from backend.supervised_head import (
    DEFAULT_CROP_EXPANSION,
    FEATURE_DIM,
    TARGET_CLASSES,
    compute_binary_metrics,
    sanitize_box,
    validate_head_params,
)

CONTEXT_EXPANSIONS: list[float] = [0.0, 0.12, 0.25]
STRATA_KEYS: list[str] = [
    "0_<16",
    "0_16-32",
    "0_>=32",
    "1_<16",
    "1_16-32",
    "1_>=32",
]


def atomic_json(path: Path, value: Any, attempts: int = 40) -> None:
    """Safely write JSON file with atomic rename and Windows retry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f".tmp.{os.getpid()}_{random.randint(1000, 9999)}")
    temp_path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    for attempt in range(attempts):
        try:
            os.replace(temp_path, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05)


def resolve_bounded_path(base: Path, rel: str | Path) -> Path:
    """Resolve a relative path strictly inside base directory, rejecting traversal and symlink escapes."""
    if not isinstance(rel, (str, Path)):
        raise TypeError(f"rel must be str or Path, got {type(rel)!r}")
    rel_str = str(rel).strip()
    if not rel_str:
        raise ValueError("Empty relative path rejected")
    if rel_str.startswith("/") or rel_str.startswith("\\"):
        raise ValueError(f"Anchored path rejected: {rel_str}")
    p = Path(rel_str)
    if p.is_absolute() or bool(p.drive) or bool(p.root):
        raise ValueError(f"Absolute path rejected: {rel_str}")
    if any(part == ".." for part in p.parts):
        raise ValueError(f"Path traversal detected: {rel_str}")

    b = base.resolve()
    target = (b / p).resolve()
    try:
        target.relative_to(b)
    except ValueError:
        raise ValueError(f"Path traversal detected: {rel_str} escapes {base}")

    if target.is_symlink() or (b / p).is_symlink():
        if not target.is_relative_to(b):
            raise ValueError(f"Symlink traversal detected: {rel_str} escapes {base}")

    return target


def validate_output_directory(output_arg: str | Path, project_root: Path) -> Path:
    """Validate that output directory is a new, strict descendant of project_root/runs."""
    runs_dir = (project_root / "runs").resolve()
    p = Path(output_arg)
    out_dir = (project_root / p).resolve() if not p.is_absolute() else p.resolve()

    try:
        out_dir.relative_to(runs_dir)
    except ValueError:
        raise ValueError(
            f"Output directory must be a strict descendant of {runs_dir}, got {out_dir}"
        )

    if out_dir == runs_dir:
        raise ValueError(
            f"Output directory must be a strict descendant of {runs_dir}, not runs directory itself"
        )

    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    return out_dir


def parse_yolo_line(
    line: str,
    line_idx: int,
    img_w: int,
    img_h: int,
) -> dict[str, Any]:
    """Parse and strictly validate a single YOLO annotation line."""
    parts = line.strip().split()
    if len(parts) != 5:
        raise ValueError(
            f"Line {line_idx}: expected exactly 5 tokens (class xc yc w h), got {len(parts)}: {parts!r}"
        )

    try:
        class_id = int(parts[0])
    except ValueError:
        raise ValueError(f"Line {line_idx}: non-integer classId '{parts[0]}'")

    if class_id not in (0, 1):
        raise ValueError(f"Line {line_idx}: classId {class_id} not in (0, 1)")

    coords: list[float] = []
    for token_idx, val_str in enumerate(parts[1:5], start=1):
        try:
            val = float(val_str)
        except ValueError:
            raise ValueError(f"Line {line_idx}: non-float coordinate token {token_idx} '{val_str}'")
        if not math.isfinite(val):
            raise ValueError(f"Line {line_idx}: non-finite coordinate token {token_idx} {val}")
        coords.append(val)

    xc, yc, w, h = coords
    if not (0.0 <= xc <= 1.0):
        raise ValueError(f"Line {line_idx}: xc {xc} out of normalized range [0.0, 1.0]")
    if not (0.0 <= yc <= 1.0):
        raise ValueError(f"Line {line_idx}: yc {yc} out of normalized range [0.0, 1.0]")
    if not (0.0 < w <= 1.0):
        raise ValueError(f"Line {line_idx}: w {w} out of positive range (0.0, 1.0]")
    if not (0.0 < h <= 1.0):
        raise ValueError(f"Line {line_idx}: h {h} out of positive range (0.0, 1.0]")

    w_px = w * img_w
    h_px = h * img_h
    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h

    min_side = min(w_px, h_px)
    if min_side <= 0.0 or not math.isfinite(min_side):
        raise ValueError(f"Line {line_idx}: non-positive or non-finite min_side: {min_side}")

    return {
        "line_idx": line_idx,
        "class_id": class_id,
        "xc": xc,
        "yc": yc,
        "w": w,
        "h": h,
        "box_px": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
        "w_px": round(w_px, 4),
        "h_px": round(h_px, 4),
        "min_side": round(min_side, 4),
    }


def validate_class_counts(
    expected: Any,
    actual: dict[int, int],
    label_name: str,
) -> None:
    """Validate expected class_counts against actual parsed class counts."""
    if isinstance(expected, dict):
        for k, v in expected.items():
            k_str = str(k).strip().lower()
            try:
                exp_v = int(v)
            except (ValueError, TypeError):
                continue
            if k_str in ("0", "hardhat", "class0"):
                if actual[0] != exp_v:
                    raise ValueError(
                        f"Class 0 count mismatch for {label_name}: expected {exp_v}, got {actual[0]}"
                    )
            elif k_str in ("1", "person", "nonhardhat", "class1"):
                if actual[1] != exp_v:
                    raise ValueError(
                        f"Class 1 count mismatch for {label_name}: expected {exp_v}, got {actual[1]}"
                    )
    elif isinstance(expected, (list, tuple)) and len(expected) >= 2:
        if actual[0] != int(expected[0]):
            raise ValueError(
                f"Class 0 count mismatch for {label_name}: expected {expected[0]}, got {actual[0]}"
            )
        if actual[1] != int(expected[1]):
            raise ValueError(
                f"Class 1 count mismatch for {label_name}: expected {expected[1]}, got {actual[1]}"
            )


def get_stratum_key(class_id: int, min_side: float) -> str:
    """Map class_id (0 or 1) and min_side (pixels) to one of 6 strata."""
    if class_id not in (0, 1):
        raise ValueError(f"Invalid class_id: {class_id}")
    if min_side < 16.0:
        bucket = "<16"
    elif min_side < 32.0:
        bucket = "16-32"
    else:
        bucket = ">=32"
    return f"{class_id}_{bucket}"


def load_manifest(
    manifest_path: Path,
    dataset_root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], str, int]:
    """Load manifest JSON, hash it, and strictly filter out Test rows BEFORE opening any image or label file."""
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest().lower()
    data = json.loads(manifest_bytes.decode("utf-8"))

    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        for k in ("manifest", "rows", "cases", "images", "items"):
            if k in data and isinstance(data[k], list):
                rows = data[k]
                break
        else:
            raise ValueError(f"Manifest dict has no recognized list key: {list(data.keys())}")
    else:
        raise ValueError(f"Manifest must be JSON list or dict, got {type(data).__name__}")

    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    seen_ids: set[str] = set()
    test_rows_filtered = 0

    for row_idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        item_id = str(row.get("id", f"row_{row_idx}")).strip()
        if not item_id:
            raise ValueError(f"Row {row_idx} has empty ID")
        if item_id in seen_ids:
            raise ValueError(f"Duplicate row ID in manifest: '{item_id}'")
        seen_ids.add(item_id)

        split = str(row.get("split", "")).strip().lower()
        # CRITICAL SECURITY RULE: Filter out Test rows BEFORE touching any filesystem path
        if split == "test":
            test_rows_filtered += 1
            continue
        if split not in ("train", "val"):
            continue

        img_rel = (
            row.get("image")
            or row.get("output_image")
            or row.get("image_path")
            or row.get("file_name")
        )
        lbl_rel = (
            row.get("label")
            or row.get("output_label")
            or row.get("label_path")
        )
        if not img_rel or not lbl_rel:
            raise ValueError(f"Row '{item_id}' missing relative image or label path")

        width = row.get("width")
        height = row.get("height")

        img_sha = row.get("sha256") or row.get("image_sha256")
        if img_sha is not None:
            img_sha = str(img_sha).strip().lower()

        lbl_sha = row.get("label_sha256")
        if lbl_sha is not None:
            lbl_sha = str(lbl_sha).strip().lower()

        by_split[split].append({
            "id": item_id,
            "split": split,
            "image": str(img_rel),
            "label": str(lbl_rel),
            "width": int(width) if width is not None else None,
            "height": int(height) if height is not None else None,
            "class_counts": row.get("class_counts"),
            "image_sha256": img_sha,
            "label_sha256": lbl_sha,
        })

    return by_split, manifest_sha256, test_rows_filtered


def select_train_crops(
    train_items: list[dict[str, Any]],
    dataset_root: Path,
    train_per_stratum: int = 800,
    seed: int = 42,
    max_per_image_class: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int], str, dict[str, int]]:
    """Deterministically select balanced train boxes across 6 class-size strata with multi-context views."""
    strata_pools: dict[str, list[dict[str, Any]]] = {k: [] for k in STRATA_KEYS}
    used_label_hashes: list[str] = []
    integrity_counts = {
        "labelHashesChecked": 0,
        "classCountsChecked": 0,
    }

    # Sort items deterministically by ID
    sorted_items = sorted(train_items, key=lambda x: str(x["id"]))

    for item in sorted_items:
        lbl_path = resolve_bounded_path(dataset_root, item["label"])
        raw_lbl_bytes = lbl_path.read_bytes()
        act_lbl_sha = hashlib.sha256(raw_lbl_bytes).hexdigest().lower()

        exp_lbl_sha = item.get("label_sha256")
        if exp_lbl_sha:
            if act_lbl_sha != exp_lbl_sha:
                raise ValueError(
                    f"Label SHA256 mismatch for {item['label']}: expected {exp_lbl_sha}, got {act_lbl_sha}"
                )
            integrity_counts["labelHashesChecked"] += 1

        used_label_hashes.append(
            hashlib.sha256(f"{item['label']}:{act_lbl_sha}".encode("utf-8")).hexdigest()
        )

        img_w = item.get("width")
        img_h = item.get("height")
        if img_w is None or img_h is None or img_w <= 0 or img_h <= 0:
            img_path = resolve_bounded_path(dataset_root, item["image"])
            from PIL import Image

            with Image.open(img_path) as im:
                img_w, img_h = im.size

        lines = [line.strip() for line in raw_lbl_bytes.decode("utf-8").splitlines() if line.strip()]
        img_boxes: list[dict[str, Any]] = []
        actual_class_counts: dict[int, int] = {0: 0, 1: 0}

        for line_idx, line in enumerate(lines):
            box_info = parse_yolo_line(line, line_idx, img_w, img_h)
            img_boxes.append(box_info)
            actual_class_counts[box_info["class_id"]] += 1

        exp_counts = item.get("class_counts")
        if exp_counts is not None:
            validate_class_counts(exp_counts, actual_class_counts, item["label"])
            integrity_counts["classCountsChecked"] += 1

        # Put ALL valid boxes into strata pools before caps
        for b in img_boxes:
            stratum_key = get_stratum_key(b["class_id"], b["min_side"])
            strata_pools[stratum_key].append({
                "image_id": str(item["id"]),
                "image_rel": str(item["image"]),
                "label_rel": str(item["label"]),
                "img_w": img_w,
                "img_h": img_h,
                "expected_image_sha256": item.get("image_sha256"),
                "class_id": b["class_id"],
                "line_idx": b["line_idx"],
                "box_px": b["box_px"],
                "min_side": b["min_side"],
                "stratum": stratum_key,
            })

    # Availability means all valid boxes before caps
    strata_availability: dict[str, int] = {k: len(strata_pools[k]) for k in STRATA_KEYS}

    # Interleave candidates per stratum across images for fair deterministic selection
    interleaved_pools: dict[str, list[dict[str, Any]]] = {}
    for s_key in STRATA_KEYS:
        boxes = strata_pools[s_key]
        candidates_by_img: dict[str, list[dict[str, Any]]] = {}
        for b in sorted(boxes, key=lambda x: (x["image_id"], x["line_idx"])):
            candidates_by_img.setdefault(b["image_id"], []).append(b)

        sorted_img_ids = sorted(candidates_by_img.keys())
        max_b_count = max((len(candidates_by_img[iid]) for iid in sorted_img_ids), default=0)

        interleaved: list[dict[str, Any]] = []
        for b_idx in range(max_b_count):
            for iid in sorted_img_ids:
                img_boxes = candidates_by_img[iid]
                if b_idx < len(img_boxes):
                    interleaved.append(img_boxes[b_idx])
        interleaved_pools[s_key] = interleaved

    # Deterministic size-stratum round-robin selection enforcing shared per-image/class cap across strata
    pool_pointers: dict[str, int] = {k: 0 for k in STRATA_KEYS}
    strata_selected_boxes: dict[str, list[dict[str, Any]]] = {k: [] for k in STRATA_KEYS}
    per_image_class_selected: dict[tuple[str, int], int] = {}
    selected_box_uids: set[tuple[str, int]] = set()

    active_strata = [k for k in STRATA_KEYS if len(interleaved_pools[k]) > 0]

    while active_strata:
        made_progress = False
        for s_key in list(active_strata):
            if len(strata_selected_boxes[s_key]) >= train_per_stratum:
                active_strata.remove(s_key)
                continue

            pool = interleaved_pools[s_key]
            selected_in_stratum = False

            while pool_pointers[s_key] < len(pool):
                candidate = pool[pool_pointers[s_key]]
                pool_pointers[s_key] += 1

                uid = (candidate["image_id"], candidate["line_idx"])
                if uid in selected_box_uids:
                    continue

                img_class_key = (candidate["image_id"], candidate["class_id"])
                cur_img_class_count = per_image_class_selected.get(img_class_key, 0)
                if cur_img_class_count >= max_per_image_class:
                    continue

                selected_box_uids.add(uid)
                per_image_class_selected[img_class_key] = cur_img_class_count + 1
                strata_selected_boxes[s_key].append(candidate)
                selected_in_stratum = True
                made_progress = True
                break  # Covered this size group, move round-robin to next

            if pool_pointers[s_key] >= len(pool) and not selected_in_stratum:
                active_strata.remove(s_key)

        if not made_progress:
            break

    strata_selected_counts: dict[str, int] = {}
    selected_base_boxes: list[dict[str, Any]] = []
    for s_key in STRATA_KEYS:
        boxes = strata_selected_boxes[s_key]
        strata_selected_counts[s_key] = len(boxes)
        selected_base_boxes.extend(sorted(boxes, key=lambda x: (x["image_id"], x["line_idx"])))

    # Multi-context crop expansion [0.0, 0.12, 0.25] and sample weight computation
    active_strata_count = sum(1 for k in STRATA_KEYS if strata_selected_counts.get(k, 0) > 0)
    if active_strata_count == 0 or len(selected_base_boxes) == 0:
        raise ValueError("Train crop selection yielded zero valid base boxes across all strata")

    final_train_crops: list[dict[str, Any]] = []

    for base_box in selected_base_boxes:
        s_key = base_box["stratum"]
        m_s = strata_selected_counts[s_key]
        # Each stratum contributes equally: weight W_s = 1.0 / (active_strata_count * m_s)
        w_base = 1.0 / (active_strata_count * m_s)

        valid_contexts: list[dict[str, Any]] = []
        for exp in CONTEXT_EXPANSIONS:
            crop_box = sanitize_box(
                base_box["box_px"],
                base_box["img_w"],
                base_box["img_h"],
                min_side=1,
                crop_expansion=exp,
            )
            if crop_box is not None:
                valid_contexts.append({
                    "expansion": exp,
                    "crop_box": list(crop_box),
                })

        if not valid_contexts:
            continue

        # Each base box total weight is equal within stratum regardless of contexts
        w_per_context = w_base / len(valid_contexts)
        for ctx in valid_contexts:
            final_train_crops.append({
                "image_id": base_box["image_id"],
                "image_rel": base_box["image_rel"],
                "label_rel": base_box["label_rel"],
                "img_w": base_box["img_w"],
                "img_h": base_box["img_h"],
                "expected_image_sha256": base_box.get("expected_image_sha256"),
                "class_id": base_box["class_id"],
                "line_idx": base_box["line_idx"],
                "base_box": base_box["box_px"],
                "min_side": base_box["min_side"],
                "stratum": s_key,
                "expansion": ctx["expansion"],
                "crop_box": ctx["crop_box"],
                "sample_weight": w_per_context,
            })

    used_labels_sha256 = hashlib.sha256("".join(sorted(used_label_hashes)).encode("utf-8")).hexdigest()
    return final_train_crops, strata_availability, strata_selected_counts, used_labels_sha256, integrity_counts


def select_val_crops(
    val_items: list[dict[str, Any]],
    dataset_root: Path,
    val_per_image: int = 8,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], str, dict[str, int]]:
    """Deterministically select natural unbalanced Val crops with multi-context views."""
    sorted_items = sorted(val_items, key=lambda x: str(x["id"]))
    val_base_boxes: list[dict[str, Any]] = []
    used_label_hashes: list[str] = []
    integrity_counts = {
        "labelHashesChecked": 0,
        "classCountsChecked": 0,
    }

    for item_idx, item in enumerate(sorted_items):
        lbl_path = resolve_bounded_path(dataset_root, item["label"])
        raw_lbl_bytes = lbl_path.read_bytes()
        act_lbl_sha = hashlib.sha256(raw_lbl_bytes).hexdigest().lower()

        exp_lbl_sha = item.get("label_sha256")
        if exp_lbl_sha:
            if act_lbl_sha != exp_lbl_sha:
                raise ValueError(
                    f"Label SHA256 mismatch for {item['label']}: expected {exp_lbl_sha}, got {act_lbl_sha}"
                )
            integrity_counts["labelHashesChecked"] += 1

        used_label_hashes.append(
            hashlib.sha256(f"{item['label']}:{act_lbl_sha}".encode("utf-8")).hexdigest()
        )

        img_w = item.get("width")
        img_h = item.get("height")
        if img_w is None or img_h is None or img_w <= 0 or img_h <= 0:
            img_path = resolve_bounded_path(dataset_root, item["image"])
            from PIL import Image

            with Image.open(img_path) as im:
                img_w, img_h = im.size

        lines = [line.strip() for line in raw_lbl_bytes.decode("utf-8").splitlines() if line.strip()]
        img_boxes: list[dict[str, Any]] = []
        actual_class_counts: dict[int, int] = {0: 0, 1: 0}

        for line_idx, line in enumerate(lines):
            b_info = parse_yolo_line(line, line_idx, img_w, img_h)
            img_boxes.append(b_info)
            actual_class_counts[b_info["class_id"]] += 1

        exp_counts = item.get("class_counts")
        if exp_counts is not None:
            validate_class_counts(exp_counts, actual_class_counts, item["label"])
            integrity_counts["classCountsChecked"] += 1

        # Cap per image deterministically
        if len(img_boxes) > val_per_image:
            img_rng = random.Random(seed + item_idx * 500 + 13)
            sampled = img_rng.sample(img_boxes, val_per_image)
            selected = sorted(sampled, key=lambda b: b["line_idx"])
        else:
            selected = sorted(img_boxes, key=lambda b: b["line_idx"])

        for b in selected:
            stratum_key = get_stratum_key(b["class_id"], b["min_side"])
            val_base_boxes.append({
                "image_id": str(item["id"]),
                "image_rel": str(item["image"]),
                "label_rel": str(item["label"]),
                "img_w": img_w,
                "img_h": img_h,
                "expected_image_sha256": item.get("image_sha256"),
                "class_id": b["class_id"],
                "line_idx": b["line_idx"],
                "box_px": b["box_px"],
                "min_side": b["min_side"],
                "stratum": stratum_key,
            })

    final_val_crops: list[dict[str, Any]] = []
    for base_box in val_base_boxes:
        for exp in CONTEXT_EXPANSIONS:
            crop_box = sanitize_box(
                base_box["box_px"],
                base_box["img_w"],
                base_box["img_h"],
                min_side=1,
                crop_expansion=exp,
            )
            if crop_box is not None:
                final_val_crops.append({
                    "image_id": base_box["image_id"],
                    "image_rel": base_box["image_rel"],
                    "class_id": base_box["class_id"],
                    "line_idx": base_box["line_idx"],
                    "base_box": base_box["box_px"],
                    "min_side": base_box["min_side"],
                    "stratum": base_box["stratum"],
                    "expansion": exp,
                    "crop_box": list(crop_box),
                    "expected_image_sha256": base_box.get("expected_image_sha256"),
                    "img_w": base_box["img_w"],
                    "img_h": base_box["img_h"],
                })

    val_labels_sha256 = hashlib.sha256("".join(sorted(used_label_hashes)).encode("utf-8")).hexdigest()
    return final_val_crops, val_labels_sha256, integrity_counts


def encode_crops_streaming(
    crops: list[dict[str, Any]],
    dataset_root: Path,
    encoder: Any,
    preprocess: Any,
    device: str,
    batch_size: int = 32,
    progress_file: Path | None = None,
    phase_name: str = "encoding_train",
) -> tuple[Any, list[int], list[float], dict[str, int]]:
    """Stream and encode image crops in batches, returning normalized L2 float32 torch.Tensor."""
    import io
    import torch
    from PIL import Image

    total_crops = len(crops)
    all_feats: list[torch.Tensor] = []
    all_labels: list[int] = []
    all_weights: list[float] = []

    current_img_rel: str | None = None
    current_img: Image.Image | None = None
    verified_images: set[str] = set()

    integrity_counts = {
        "imageHashesChecked": 0,
        "dimensionsChecked": 0,
    }

    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            for start_idx in range(0, total_crops, batch_size):
                batch_crops = crops[start_idx : start_idx + batch_size]
                batch_tensors: list[torch.Tensor] = []
                batch_labels: list[int] = []
                batch_weights: list[float] = []

                for c in batch_crops:
                    img_rel = c["image_rel"]
                    if img_rel != current_img_rel:
                        if current_img is not None:
                            current_img.close()
                        current_img_rel = img_rel
                        img_path = resolve_bounded_path(dataset_root, img_rel)
                        raw_img_bytes = img_path.read_bytes()

                        if img_rel not in verified_images:
                            exp_sha = c.get("expected_image_sha256")
                            if exp_sha:
                                act_sha = hashlib.sha256(raw_img_bytes).hexdigest().lower()
                                if act_sha != exp_sha.lower():
                                    raise ValueError(
                                        f"Image SHA256 mismatch for {img_rel}: expected {exp_sha}, got {act_sha}"
                                    )
                                integrity_counts["imageHashesChecked"] += 1

                            with Image.open(io.BytesIO(raw_img_bytes)) as probe_im:
                                act_w, act_h = probe_im.size
                                exp_w = c.get("img_w")
                                exp_h = c.get("img_h")
                                if exp_w is not None and exp_w > 0 and act_w != exp_w:
                                    raise ValueError(
                                        f"Image width mismatch for {img_rel}: expected {exp_w}, got {act_w}"
                                    )
                                if exp_h is not None and exp_h > 0 and act_h != exp_h:
                                    raise ValueError(
                                        f"Image height mismatch for {img_rel}: expected {exp_h}, got {act_h}"
                                    )
                                if exp_w is not None and exp_h is not None:
                                    integrity_counts["dimensionsChecked"] += 1
                                current_img = probe_im.convert("RGB")
                            verified_images.add(img_rel)
                        else:
                            with Image.open(io.BytesIO(raw_img_bytes)) as opened:
                                current_img = opened.convert("RGB")

                    cx1, cy1, cx2, cy2 = c["crop_box"]
                    crop = current_img.crop((cx1, cy1, cx2, cy2))
                    tensor = preprocess(crop)
                    batch_tensors.append(tensor)
                    batch_labels.append(c["class_id"])
                    batch_weights.append(c.get("sample_weight", 1.0))

                if not batch_tensors:
                    continue

                stacked = torch.stack(batch_tensors).to(device)
                feats = encoder.encode_image(stacked).float()
                if not torch.all(torch.isfinite(feats)):
                    raise RuntimeError("CLIP encoder produced non-finite image features")

                norms = feats.norm(dim=-1, keepdim=True)
                if torch.any(norms == 0) or not torch.all(torch.isfinite(norms)):
                    raise RuntimeError("CLIP encoder produced zero or non-finite feature norms")

                feats_l2 = (feats / norms).cpu()
                all_feats.append(feats_l2)
                all_labels.extend(batch_labels)
                all_weights.extend(batch_weights)

                if progress_file is not None and (start_idx % (batch_size * 5) == 0 or start_idx + batch_size >= total_crops):
                    atomic_json(
                        progress_file,
                        {
                            "phase": phase_name,
                            "processed": min(total_crops, start_idx + len(batch_crops)),
                            "total": total_crops,
                            "elapsedSeconds": round(time.perf_counter() - t0, 2),
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    )
    finally:
        if current_img is not None:
            current_img.close()

    if all_feats:
        features_tensor = torch.cat(all_feats, dim=0)
    else:
        features_tensor = torch.empty((0, FEATURE_DIM), dtype=torch.float32)

    return features_tensor, all_labels, all_weights, integrity_counts


def train_logistic_head(
    features: Any,
    labels: list[int] | Any,
    weights: list[float] | Any,
    steps: int = 600,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    progress_file: Path | None = None,
) -> tuple[list[float], float, float, float]:
    """Train fresh 512-D binary logistic head with weighted BCEWithLogitsLoss. Never initialize from V6."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    t0 = time.perf_counter()

    head = nn.Linear(FEATURE_DIM, 1, bias=True)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)

    if isinstance(labels, torch.Tensor):
        lbl_tensor = labels.float()
    else:
        lbl_tensor = torch.tensor(labels, dtype=torch.float32)

    # Class 0 (hardhat) -> 1.0; Class 1 (nonhardhat) -> 0.0
    targets = (lbl_tensor == 0).float().unsqueeze(1)

    if isinstance(weights, torch.Tensor):
        w_tensor = weights.float().unsqueeze(1)
    else:
        w_tensor = torch.tensor(weights, dtype=torch.float32).unsqueeze(1)

    # Normalize weights so mean is 1.0 to keep effective learning rate scale stable
    mean_w = w_tensor.mean()
    if mean_w > 0:
        w_norm = w_tensor / mean_w
    else:
        w_norm = torch.ones_like(w_tensor)

    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(weight=w_norm, reduction="mean")

    x = features.float()
    last_loss = 0.0

    for step in range(1, steps + 1):
        optimizer.zero_grad()
        logits = head(x)
        if not torch.all(torch.isfinite(logits)):
            raise RuntimeError(f"Non-finite logits at step {step}")

        loss = criterion(logits, targets)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss {loss.item()} at step {step}")

        loss.backward()

        for p in head.parameters():
            if p.grad is not None and not torch.all(torch.isfinite(p.grad)):
                raise RuntimeError(f"Non-finite gradients at step {step}")

        optimizer.step()

        for p in head.parameters():
            if not torch.all(torch.isfinite(p.data)):
                raise RuntimeError(f"Non-finite model weights at step {step}")

        last_loss = float(loss.item())

        if progress_file is not None and (step % 50 == 0 or step == steps):
            atomic_json(
                progress_file,
                {
                    "phase": "training",
                    "step": step,
                    "totalSteps": steps,
                    "loss": round(last_loss, 6),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )

    elapsed = time.perf_counter() - t0
    w_list = [float(v) for v in head.weight.squeeze().detach().cpu().tolist()]
    b_val = float(head.bias.item())
    return w_list, b_val, last_loss, elapsed


def predict_probabilities_simple(
    features: Any,
    weights: list[float],
    bias: float,
) -> list[float]:
    """Compute p(hardhat) = sigmoid(X @ w + b) for normalized L2 features."""
    import torch

    if isinstance(features, torch.Tensor):
        x = features.detach().cpu().float()
    else:
        x = torch.tensor(features, dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32).view(-1, 1)
    b = float(bias)

    with torch.no_grad():
        logits = torch.matmul(x, w).squeeze(-1) + b
        if not torch.all(torch.isfinite(logits)):
            raise RuntimeError("Non-finite logits computed during prediction")
        probs = torch.sigmoid(logits).tolist()

    if isinstance(probs, float):
        probs = [probs]

    for p in probs:
        if not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise RuntimeError(f"Invalid probability: {p}")

    return [float(p) for p in probs]


def group_val_predictions(
    val_crops: list[dict[str, Any]],
    probs: list[float],
    expected_contexts: tuple[float, ...] | None = CONTEXT_EXPANSIONS,
) -> list[dict[str, Any]]:
    """Group Val multi-context predictions back to unique base boxes."""
    if len(val_crops) != len(probs):
        raise ValueError(
            f"Length mismatch: {len(val_crops)} val_crops vs {len(probs)} probs"
        )

    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    expected_exp_set = {round(e, 4) for e in expected_contexts} if expected_contexts is not None else None

    for idx, (c, p) in enumerate(zip(val_crops, probs)):
        p_val = float(p)
        if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
            raise ValueError(
                f"Crop index {idx}: non-finite or out-of-range probability {p_val}"
            )

        key = (str(c["image_id"]), int(c["line_idx"]))
        exp = round(float(c["expansion"]), 4)

        if key not in grouped:
            grouped[key] = {
                "image_id": str(c["image_id"]),
                "image_rel": str(c["image_rel"]),
                "class_id": int(c["class_id"]),
                "line_idx": int(c["line_idx"]),
                "base_box": list(c["base_box"]),
                "min_side": float(c["min_side"]),
                "stratum": str(c["stratum"]),
                "probs_by_context": {},
            }
        else:
            if grouped[key]["class_id"] != int(c["class_id"]):
                raise ValueError(
                    f"Conflicting class_id for base box {key}: {grouped[key]['class_id']} vs {c['class_id']}"
                )
            if grouped[key]["base_box"] != list(c["base_box"]):
                raise ValueError(
                    f"Conflicting base_box for base box {key}: {grouped[key]['base_box']} vs {c['base_box']}"
                )
            if exp in grouped[key]["probs_by_context"]:
                raise ValueError(
                    f"Duplicate context expansion {exp} for base box {key}"
                )

        grouped[key]["probs_by_context"][exp] = p_val

    grouped_list: list[dict[str, Any]] = []
    for (img_id, l_idx), item in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        present_exps = set(item["probs_by_context"].keys())
        if expected_exp_set is not None:
            if present_exps != expected_exp_set:
                raise ValueError(
                    f"Base box {(img_id, l_idx)} missing required contexts: "
                    f"expected {sorted(expected_exp_set)}, got {sorted(present_exps)}"
                )

        context_probs = list(item["probs_by_context"].values())
        if not context_probs:
            continue
        p_min = min(context_probs)
        # Median: lower median if even
        s_probs = sorted(context_probs)
        p_med = s_probs[(len(s_probs) - 1) // 2]

        item["p_min"] = p_min
        item["p_median"] = p_med
        grouped_list.append(item)

    return grouped_list


def evaluate_threshold_on_grouped(
    grouped_boxes: list[dict[str, Any]],
    group_key: str = "p_min",
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate binary classification metrics on grouped base boxes at a given threshold."""
    y_true: list[int] = []
    y_pred: list[int] = []

    for b in grouped_boxes:
        prob = b[group_key]
        y_true.append(b["class_id"])
        # prob is p(hardhat); class 0 is hardhat, class 1 is nonhardhat
        pred = 0 if prob >= threshold else 1
        y_pred.append(pred)

    metrics = compute_binary_metrics(y_true, y_pred)

    # Compute macro F1 and balanced recall
    # Class 0 (hardhat) F1 is metrics["f1"]
    f1_0 = metrics.get("f1")
    # Class 1 (nonhardhat) F1
    tn = metrics["tn"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    denom_1 = 2 * tn + fp + fn
    f1_1 = float((2 * tn) / denom_1) if denom_1 > 0 and (tn + fp) > 0 else None

    if f1_0 is not None and f1_1 is not None:
        macro_f1 = float((f1_0 + f1_1) / 2.0)
    elif f1_0 is not None:
        macro_f1 = f1_0
    elif f1_1 is not None:
        macro_f1 = f1_1
    else:
        macro_f1 = None

    r0 = metrics.get("hardhat_recall")
    r1 = metrics.get("nonhardhat_recall")
    if r0 is not None and r1 is not None:
        balanced_recall = float((r0 + r1) / 2.0)
    else:
        balanced_recall = None

    return {
        "threshold": round(threshold, 4),
        "group_key": group_key,
        "macro_f1": macro_f1,
        "balanced_recall": balanced_recall,
        "f1_class0": f1_0,
        "f1_class1": f1_1,
        **metrics,
    }


def optimize_threshold_val(
    grouped_boxes: list[dict[str, Any]],
    group_key: str = "p_min",
    target_pr: float = 0.93,
    grid_steps: int = 180,
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    """Select threshold on Val by optimizing macro F1 / balanced recall, recording target P/R status."""
    probs = [b[group_key] for b in grouped_boxes]
    grid = [round(i / grid_steps, 4) for i in range(1, grid_steps)]
    candidates = sorted(set(grid + [round(p, 4) for p in probs]))

    best_score = -1.0
    best_t = 0.50
    best_metrics: dict[str, Any] = {}

    for t in candidates:
        if not (0.05 <= t <= 0.95):
            continue
        eval_res = evaluate_threshold_on_grouped(grouped_boxes, group_key=group_key, threshold=t)
        macro_f1 = eval_res.get("macro_f1")
        bal_rec = eval_res.get("balanced_recall")

        # Optimization criterion: macro_f1 if available, else balanced_recall
        score = macro_f1 if macro_f1 is not None else (bal_rec if bal_rec is not None else 0.0)

        # Tie-breaker: prefer threshold closer to balanced recall
        if score > best_score or (math.isclose(score, best_score, abs_tol=1e-5) and abs(t - 0.5) < abs(best_t - 0.5)):
            best_score = score
            best_t = t
            best_metrics = eval_res

    if not best_metrics:
        best_t = 0.50
        best_metrics = evaluate_threshold_on_grouped(grouped_boxes, group_key=group_key, threshold=0.50)

    # Report P/R targets for BOTH 0 and 1 using exact confusion counts; missing denominators remain None
    # Class 0: hardhat
    p0 = best_metrics.get("hardhat_precision")
    r0 = best_metrics.get("hardhat_recall")

    # Class 1: person / nonhardhat
    tn = best_metrics.get("tn", 0)
    fp = best_metrics.get("fp", 0)
    fn = best_metrics.get("fn", 0)

    denom_p1 = tn + fn
    p1 = float(tn / denom_p1) if denom_p1 > 0 else None

    denom_r1 = tn + fp
    r1 = float(tn / denom_r1) if denom_r1 > 0 else None

    p0_met = bool(p0 is not None and p0 >= target_pr)
    r0_met = bool(r0 is not None and r0 >= target_pr)
    p1_met = bool(p1 is not None and p1 >= target_pr)
    r1_met = bool(r1 is not None and r1 >= target_pr)

    target_status = {
        "target": target_pr,
        "class0_hardhat": {
            "precision": p0,
            "recall": r0,
            "precision_met": p0_met,
            "recall_met": r0_met,
            "both_met": bool(p0_met and r0_met),
        },
        "class1_person": {
            "precision": p1,
            "recall": r1,
            "precision_met": p1_met,
            "recall_met": r1_met,
            "both_met": bool(p1_met and r1_met),
        },
        "all_targets_met": bool(p0_met and r0_met and p1_met and r1_met),
    }

    return best_t, best_metrics, target_status


def evaluate_per_size_metrics(
    grouped_boxes: list[dict[str, Any]],
    group_key: str,
    threshold: float,
) -> dict[str, Any]:
    """Compute confusion metrics per size bucket (<16, 16-32, >=32)."""
    buckets = {
        "<16": [b for b in grouped_boxes if b["min_side"] < 16.0],
        "16-32": [b for b in grouped_boxes if 16.0 <= b["min_side"] < 32.0],
        ">=32": [b for b in grouped_boxes if b["min_side"] >= 32.0],
    }

    results: dict[str, Any] = {}
    for bucket_name, subset in buckets.items():
        if subset:
            results[bucket_name] = evaluate_threshold_on_grouped(
                subset, group_key=group_key, threshold=threshold
            )
        else:
            results[bucket_name] = {"count": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0}
    return results


def run_training_pipeline(
    dataset_path: Path,
    output_path: Path,
    device: str = "cpu",
    batch_size: int = 32,
    train_per_stratum: int = 800,
    val_per_image: int = 8,
    steps: int = 600,
    seed: int = 42,
    baseline_head_path: Path | None = None,
) -> dict[str, Any]:
    """Execute complete offline candidate training pipeline."""
    project_root = ROOT
    out_dir = validate_output_directory(output_path, project_root)
    out_dir.mkdir(parents=True, exist_ok=False)

    progress_file = out_dir / "progress.json"
    atomic_json(
        progress_file,
        {
            "phase": "starting",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    manifest_file = dataset_path / "manifest.json"
    if not manifest_file.is_file():
        alt_manifest = dataset_path / "reports" / "split_manifest.json"
        if alt_manifest.is_file():
            manifest_file = alt_manifest
        else:
            raise FileNotFoundError(f"Manifest JSON not found at {manifest_file}")

    by_split, manifest_sha256, test_rows_filtered = load_manifest(manifest_file, dataset_path)

    # 1. Selection
    train_crops, strata_avail, strata_sel, train_labels_sha256, train_integrity = select_train_crops(
        train_items=by_split["train"],
        dataset_root=dataset_path,
        train_per_stratum=train_per_stratum,
        seed=seed,
    )

    val_crops, val_labels_sha256, val_integrity = select_val_crops(
        val_items=by_split["val"],
        dataset_root=dataset_path,
        val_per_image=val_per_image,
        seed=seed,
    )

    used_labels_combined_sha256 = hashlib.sha256(
        f"train:{train_labels_sha256}|val:{val_labels_sha256}".encode("utf-8")
    ).hexdigest()

    # Save selected-crops.json
    selected_crops_payload = {
        "provenance": {
            "manifestSha256": manifest_sha256,
            "trainCropsCount": len(train_crops),
            "valCropsCount": len(val_crops),
            "strataAvailability": strata_avail,
            "strataSelected": strata_sel,
        },
        "trainCrops": train_crops,
        "valCrops": val_crops,
    }
    atomic_json(out_dir / "selected-crops.json", selected_crops_payload)

    # 2. Load Encoder
    from backend.supervised_head import load_clip_encoder

    clip_encoder, clip_preprocess, encoder_sha256, _ = load_clip_encoder(
        project_root, device=device
    )

    # 3. Stream Encoding Train
    train_feats, train_lbls, train_w, train_enc_integrity = encode_crops_streaming(
        crops=train_crops,
        dataset_root=dataset_path,
        encoder=clip_encoder,
        preprocess=clip_preprocess,
        device=device,
        batch_size=batch_size,
        progress_file=progress_file,
        phase_name="encoding_train",
    )

    # 4. Stream Encoding Val
    val_feats, val_lbls, _, val_enc_integrity = encode_crops_streaming(
        crops=val_crops,
        dataset_root=dataset_path,
        encoder=clip_encoder,
        preprocess=clip_preprocess,
        device=device,
        batch_size=batch_size,
        progress_file=progress_file,
        phase_name="encoding_val",
    )

    # 5. Fit Fresh Logistic Head
    weights, bias, final_loss, train_elapsed = train_logistic_head(
        features=train_feats,
        labels=train_lbls,
        weights=train_w,
        steps=steps,
        seed=seed,
        progress_file=progress_file,
    )

    # 6. Predict on Val
    val_probs = predict_probabilities_simple(val_feats, weights, bias)
    grouped_val = group_val_predictions(val_crops, val_probs)

    # Evaluate minimum grouping
    min_thresh, min_metrics, min_target_status = optimize_threshold_val(
        grouped_boxes=grouped_val,
        group_key="p_min",
        target_pr=0.93,
    )
    min_per_size = evaluate_per_size_metrics(grouped_val, group_key="p_min", threshold=min_thresh)

    # Evaluate median grouping
    med_thresh, med_metrics, med_target_status = optimize_threshold_val(
        grouped_boxes=grouped_val,
        group_key="p_median",
        target_pr=0.93,
    )
    med_per_size = evaluate_per_size_metrics(grouped_val, group_key="p_median", threshold=med_thresh)

    # Per-context metrics at chosen min_thresh
    per_context_metrics: dict[str, Any] = {}
    for exp in CONTEXT_EXPANSIONS:
        exp_indices = [idx for idx, c in enumerate(val_crops) if math.isclose(c["expansion"], exp, abs_tol=1e-4)]
        if exp_indices:
            sub_true = [val_lbls[idx] for idx in exp_indices]
            sub_pred = [0 if val_probs[idx] >= min_thresh else 1 for idx in exp_indices]
            per_context_metrics[f"{exp:.2f}"] = compute_binary_metrics(sub_true, sub_pred)

    # Optional baseline head comparison
    baseline_summary = None
    if baseline_head_path is not None and Path(baseline_head_path).is_file():
        base_data = json.loads(Path(baseline_head_path).read_text(encoding="utf-8"))
        val_base = validate_head_params(base_data)
        base_w = val_base["coefficients"]
        base_b = val_base["bias"]
        base_t = val_base["threshold"]

        base_val_probs = predict_probabilities_simple(val_feats, base_w, base_b)
        base_grouped = group_val_predictions(val_crops, base_val_probs)
        base_min_eval = evaluate_threshold_on_grouped(base_grouped, group_key="p_min", threshold=base_t)
        base_med_eval = evaluate_threshold_on_grouped(base_grouped, group_key="p_median", threshold=base_t)

        baseline_summary = {
            "baselinePath": str(baseline_head_path),
            "threshold": base_t,
            "minimumGrouping": base_min_eval,
            "medianGrouping": base_med_eval,
        }

    # 7. Construct head.json
    chosen_threshold = min_thresh
    candidate_head_params = {
        "coefficients": weights,
        "bias": bias,
        "threshold": chosen_threshold,
        "crop_expansion": DEFAULT_CROP_EXPANSION,
        "encoder_sha256": encoder_sha256.lower(),
        "source_manifest_sha256": manifest_sha256,
        "dataset_manifest_sha256": manifest_sha256,
        "target_classes": dict(TARGET_CLASSES),
        "architecture": "logistic-regression-512-v11-context",
        "feature_dim": FEATURE_DIM,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    validated_head = validate_head_params(candidate_head_params)
    atomic_json(out_dir / "head.json", validated_head)

    # 8. Save summary.json
    no_test_opened = bool(
        test_rows_filtered >= 0
        and "test" not in by_split
        and all(item.get("split") != "test" for items in by_split.values() for item in items)
    )

    summary_payload = {
        "protocol": "v11-context-head-training-v1",
        "noTestOpened": no_test_opened,
        "testRowsFilteredBeforeOpening": test_rows_filtered,
        "noServingActivation": True,
        "provenance": {
            "datasetPath": str(dataset_path.resolve()),
            "outputPath": str(out_dir.resolve()),
            "manifestSha256": manifest_sha256,
            "encoderSha256": encoder_sha256,
            "usedLabelsSha256": used_labels_combined_sha256,
            "device": device,
            "seed": seed,
            "steps": steps,
            "integrityChecks": {
                "labelHashesChecked": train_integrity["labelHashesChecked"] + val_integrity["labelHashesChecked"],
                "classCountsChecked": train_integrity["classCountsChecked"] + val_integrity["classCountsChecked"],
                "imageHashesChecked": train_enc_integrity["imageHashesChecked"] + val_enc_integrity["imageHashesChecked"],
                "dimensionsChecked": train_enc_integrity["dimensionsChecked"] + val_enc_integrity["dimensionsChecked"],
            },
        },
        "strataCounts": {
            "availability": strata_avail,
            "selected": strata_sel,
        },
        "datasetCounts": {
            "trainBaseBoxes": len(selected_crops_payload["trainCrops"]) // len(CONTEXT_EXPANSIONS),
            "trainCrops": len(train_crops),
            "valBaseBoxes": len(grouped_val),
            "valCrops": len(val_crops),
        },
        "training": {
            "finalLoss": round(final_loss, 6),
            "elapsedSeconds": round(train_elapsed, 2),
            "steps": steps,
        },
        "valEvaluation": {
            "minimumGrouping": {
                "chosenThreshold": round(min_thresh, 4),
                "metrics": min_metrics,
                "target93": min_target_status,
                "perSizeMetrics": min_per_size,
            },
            "medianGrouping": {
                "chosenThreshold": round(med_thresh, 4),
                "metrics": med_metrics,
                "target93": med_target_status,
                "perSizeMetrics": med_per_size,
            },
            "perContextMetrics": per_context_metrics,
        },
        "baselineComparison": baseline_summary,
        "limitations": [
            "Offline candidate head training only; no serving configuration or active registry changed.",
            "Crop-level semantic classification metrics only; does not measure detector mAP or end-to-end recall.",
            "Decision threshold optimized strictly on Val crops with explicit macro F1 / balanced recall objective.",
            "Test split rows were filtered before opening files; Test files were never touched.",
            "Target P/R 0.93 is an exploratory research target evaluated on crop-level confusion counts, not a full detector mAP or web serving guarantee.",
        ],
    }
    atomic_json(out_dir / "summary.json", summary_payload)

    atomic_json(
        progress_file,
        {
            "phase": "completed",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    """Construct argument parser for train_v11_context_head."""
    parser = argparse.ArgumentParser(
        description="Offline candidate trainer for size-aware, multi-context head classifier."
    )
    parser.add_argument(
        "--dataset",
        default="datasets/shwd_reviewed_v11",
        help="Path to dataset root directory (default: datasets/shwd_reviewed_v11)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to new output directory (must be a strict descendant of project runs/)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device to use for CLIP encoding: 'cpu' or 'cuda:0' (default: cpu)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help="Batch size for crop encoding (default: 32)",
    )
    parser.add_argument(
        "--train-per-stratum",
        type=int,
        default=800,
        help="Maximum distinct base boxes to select per stratum (default: 800)",
    )
    parser.add_argument(
        "--val-per-image",
        type=int,
        default=8,
        help="Maximum base boxes per validation image (default: 8)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=600,
        help="Optimization steps for logistic regression (default: 600)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling and initialization (default: 42)",
    )
    parser.add_argument(
        "--baseline-head",
        default=None,
        help="Optional path to baseline head parameters JSON for comparison",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    dataset_path = Path(args.dataset)
    dataset_path = (ROOT / dataset_path).resolve() if not dataset_path.is_absolute() else dataset_path.resolve()

    output_path = Path(args.output)
    baseline_path = Path(args.baseline_head) if args.baseline_head else None

    run_training_pipeline(
        dataset_path=dataset_path,
        output_path=output_path,
        device=args.device,
        batch_size=args.batch,
        train_per_stratum=args.train_per_stratum,
        val_per_image=args.val_per_image,
        steps=args.steps,
        seed=args.seed,
        baseline_head_path=baseline_path,
    )


if __name__ == "__main__":
    main()
