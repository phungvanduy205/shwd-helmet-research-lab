"""Mine training detector errors on frozen SHWD dataset for active learning review.

This script isolates actual TRAIN errors (wrong_class and missed_head) instead of
generating random crops. All candidate review crops inherit their ground-truth
labels and are marked review_status='pending' ALWAYS.

Validation and test splits are strictly excluded and never opened.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


EXPECTED_CLASSES: dict[int, str] = {0: "hat", 1: "person"}
VALID_MODELS: set[str] = {"yolov8", "yolo11"}
DEFAULT_DATASET: str = "datasets/shwd_reviewed_v11"
DEFAULT_IMGSZ: int = 960
DEFAULT_CONFIDENCE: float = 0.35
DEFAULT_IOU: float = 0.7
DEFAULT_MATCH_IOU: float = 0.5
DEFAULT_MAX_DET: int = 300
DEFAULT_BATCH: int = 4
DEFAULT_TOP_K: int = 600
DEFAULT_DEVICE: str = "0"


def sha256_file(path: Path | str) -> str:
    """Compute SHA256 digest of a file in 1MB chunks."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found for hash calculation: {target}")
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _finite(value: Any, label: str) -> float:
    """Validate and return a finite float value, rejecting bool, NaN, and inf."""
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def compute_size_bin(min_side: float) -> str:
    """Classify bounding box into size bins based on min(width, height) in pixels.

    Bins:
        '<16'   : min_side < 16.0
        '16-32' : 16.0 <= min_side < 32.0
        '>=32'  : min_side >= 32.0
    """
    if min_side < 16.0:
        return "<16"
    if min_side < 32.0:
        return "16-32"
    return ">=32"


def compute_iou(
    box1: list[float] | tuple[float, ...],
    box2: list[float] | tuple[float, ...],
) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] boxes."""
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter_area = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    union_area = area1 + area2 - inter_area
    if union_area <= 0.0:
        return 0.0
    return float(inter_area / union_area)


def expand_box_xyxy(
    box: list[float] | tuple[float, ...],
    img_width: int,
    img_height: int,
    context_fraction: float = 0.4,
) -> list[int]:
    """Expand a bounding box [x1, y1, x2, y2] with context margin clamped to image boundaries."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {img_width}x{img_height}")
    x1, y1, x2, y2 = box
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    pad_x = w * context_fraction
    pad_y = h * context_fraction

    crop_x1 = max(0, int(math.floor(x1 - pad_x)))
    crop_y1 = max(0, int(math.floor(y1 - pad_y)))
    crop_x2 = min(img_width, int(math.ceil(x2 + pad_x)))
    crop_y2 = min(img_height, int(math.ceil(y2 + pad_y)))

    if crop_x2 <= crop_x1:
        crop_x2 = min(img_width, crop_x1 + 1)
    if crop_y2 <= crop_y1:
        crop_y2 = min(img_height, crop_y1 + 1)

    return [crop_x1, crop_y1, crop_x2, crop_y2]


def validate_output_directory(output_arg: str | Path, cwd: Path | None = None) -> Path:
    """Validate that output directory is under runs/ and does not already exist."""
    base = Path.cwd() if cwd is None else Path(cwd).resolve()
    out_path = Path(output_arg)
    if not out_path.is_absolute():
        out_path = (base / out_path).resolve()
    else:
        out_path = out_path.resolve()

    runs_root = (base / "runs").resolve()
    try:
        rel = out_path.relative_to(runs_root)
    except ValueError as exc:
        raise ValueError(f"--output must be located under 'runs' directory: got {out_path}") from exc

    if rel == Path(".") or not str(rel):
        raise ValueError("--output must be a subdirectory under runs, not runs itself")

    if out_path.exists():
        raise FileExistsError(f"Output directory already exists, refusing to overwrite: {out_path}")

    return out_path


def parse_yolo_label(
    label_path: Path,
    img_width: int,
    img_height: int,
    expected_class_counts: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Parse and validate a YOLO format label file against actual image dimensions."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {img_width}x{img_height}")

    text = label_path.read_text(encoding="utf-8")
    gt_objects: list[dict[str, Any]] = []
    class_counts = {0: 0, 1: 0}

    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Invalid label field count ({len(fields)}) at {label_path}:{line_number}")

        cls_val = _finite(fields[0], f"class at {label_path}:{line_number}")
        if cls_val not in (0.0, 1.0) or not cls_val.is_integer():
            raise ValueError(f"Invalid class {fields[0]} at {label_path}:{line_number}; must be 0 or 1")
        class_id = int(cls_val)

        x = _finite(fields[1], f"x at {label_path}:{line_number}")
        y = _finite(fields[2], f"y at {label_path}:{line_number}")
        w = _finite(fields[3], f"w at {label_path}:{line_number}")
        h = _finite(fields[4], f"h at {label_path}:{line_number}")

        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"Non-positive box width/height at {label_path}:{line_number}")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"Normalized center coords out of [0, 1] at {label_path}:{line_number}")

        x1 = (x - w / 2.0) * img_width
        y1 = (y - h / 2.0) * img_height
        x2 = (x + w / 2.0) * img_width
        y2 = (y + h / 2.0) * img_height

        x1_clip = max(0.0, min(float(img_width), x1))
        y1_clip = max(0.0, min(float(img_height), y1))
        x2_clip = max(0.0, min(float(img_width), x2))
        y2_clip = max(0.0, min(float(img_height), y2))

        box_w = x2_clip - x1_clip
        box_h = y2_clip - y1_clip
        if box_w <= 0.0 or box_h <= 0.0:
            raise ValueError(f"Box collapsed to non-positive area at {label_path}:{line_number}")

        min_side = min(box_w, box_h)
        size_bin = compute_size_bin(min_side)

        class_counts[class_id] += 1
        gt_objects.append({
            "line_number": line_number,
            "class_id": class_id,
            "class_name": EXPECTED_CLASSES[class_id],
            "box_xyxy": [round(x1_clip, 2), round(y1_clip, 2), round(x2_clip, 2), round(y2_clip, 2)],
            "box_xywh_norm": [round(x, 6), round(y, 6), round(w, 6), round(h, 6)],
            "min_side": round(min_side, 2),
            "size_bin": size_bin,
        })

    if expected_class_counts is not None:
        declared = {int(k): int(v) for k, v in expected_class_counts.items()}
        for k in (0, 1):
            declared.setdefault(k, 0)
        if declared != class_counts:
            raise ValueError(f"Class count mismatch in {label_path}: declared={declared}, actual={class_counts}")

    return gt_objects


def load_and_filter_manifest(
    manifest_path: Path,
    dataset_root: Path,
    limit: int | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Load manifest, verify digest, filter split=='train' BEFORE opening files, and validate train rows."""
    manifest_path = Path(manifest_path).resolve()
    dataset_root = Path(dataset_root).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest_sha = sha256_file(manifest_path)
    content = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(content, list) or not content:
        raise ValueError("manifest.json must contain a non-empty list of rows")

    # Filter split == 'train' BEFORE opening any image or label
    train_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for row in content:
        if not isinstance(row, dict):
            raise ValueError("Manifest rows must be objects")
        split = row.get("split")
        if split == "train":
            row_id = row.get("id")
            if not isinstance(row_id, str) or not row_id or row_id in seen_ids:
                raise ValueError(f"Invalid or duplicate train row id: {row_id}")
            seen_ids.add(row_id)
            train_rows.append(row)

    if not train_rows:
        raise ValueError("No train rows found in manifest")

    # Deterministic sort by train row ID
    train_rows.sort(key=lambda r: str(r["id"]))

    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be a positive integer")
        train_rows = train_rows[:limit]

    train_images_dir = (dataset_root / "images" / "train").resolve()
    train_labels_dir = (dataset_root / "labels" / "train").resolve()

    validated_rows: list[dict[str, Any]] = []
    for row in train_rows:
        row_id = row["id"]
        image_rel = row.get("image")
        label_rel = row.get("label")
        if not isinstance(image_rel, str) or not isinstance(label_rel, str):
            raise ValueError(f"Manifest image/label paths missing for {row_id}")

        image_parts = image_rel.replace("\\", "/").split("/")
        label_parts = label_rel.replace("\\", "/").split("/")
        if len(image_parts) != 3 or image_parts[:2] != ["images", "train"]:
            raise ValueError(f"Train image path {image_rel} must be under images/train/")
        if len(label_parts) != 3 or label_parts[:2] != ["labels", "train"]:
            raise ValueError(f"Train label path {label_rel} must be under labels/train/")

        image_path = (dataset_root / image_rel).resolve()
        label_path = (dataset_root / label_rel).resolve()

        # Path traversal checks
        try:
            image_path.relative_to(train_images_dir)
        except ValueError as exc:
            raise ValueError(f"Image path escapes train directory: {image_rel}") from exc

        try:
            label_path.relative_to(train_labels_dir)
        except ValueError as exc:
            raise ValueError(f"Label path escapes train directory: {label_rel}") from exc

        # Disallow symlinks
        if (dataset_root / image_rel).is_symlink() or image_path.is_symlink():
            raise ValueError(f"Symlinks forbidden for image: {image_rel}")
        if (dataset_root / label_rel).is_symlink() or label_path.is_symlink():
            raise ValueError(f"Symlinks forbidden for label: {label_rel}")

        if not image_path.is_file():
            raise FileNotFoundError(f"Missing train image: {image_path}")
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing train label: {label_path}")

        # Hash verification
        expected_img_sha = row.get("sha256")
        expected_lbl_sha = row.get("label_sha256")
        if not isinstance(expected_img_sha, str) or len(expected_img_sha) != 64:
            raise ValueError(f"Invalid sha256 digest in manifest for {row_id}")
        if not isinstance(expected_lbl_sha, str) or len(expected_lbl_sha) != 64:
            raise ValueError(f"Invalid label_sha256 digest in manifest for {row_id}")

        if sha256_file(image_path) != expected_img_sha.lower():
            raise ValueError(f"Image SHA256 mismatch for {row_id}")
        if sha256_file(label_path) != expected_lbl_sha.lower():
            raise ValueError(f"Label SHA256 mismatch for {row_id}")

        validated_rows.append(row)

    return manifest_sha, validated_rows


def validate_model_ontology(names: Any) -> None:
    """Assert that detector class names are exactly {0: 'hat', 1: 'person'}."""
    if isinstance(names, dict):
        name0 = names.get(0) if 0 in names else names.get("0")
        name1 = names.get(1) if 1 in names else names.get("1")
        if name0 != "hat" or name1 != "person" or len(names) != 2:
            raise ValueError(f"Detector ontology mismatch: expected {{0: 'hat', 1: 'person'}}, got {names}")
    elif isinstance(names, (list, tuple)):
        if list(names) != ["hat", "person"]:
            raise ValueError(f"Detector ontology mismatch: expected ['hat', 'person'], got {names}")
    else:
        raise ValueError(f"Detector names invalid format: {names}")


def match_predictions_to_gt(
    gt_objects: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    image_id: str,
    image_sha: str,
    label_sha: str,
    match_iou_threshold: float = 0.5,
    image_rel: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Match predictions to GT heads using maximum-cardinality one-to-one matching at IoU >= threshold.

    Matching is purely geometric and independent of class. Matches are then classified
    as correct or wrong_class. Unmatched GT heads become missed_head, and unmatched
    predictions become unreviewed_predictions.

    Returns:
        (errors, unreviewed_predictions, correct_count)
    """
    errors: list[dict[str, Any]] = []
    correct_count = 0

    # Ensure deterministic GT order by line_number regardless of caller order
    sorted_gt = sorted(gt_objects, key=lambda g: int(g.get("line_number", 0)))

    # Build adjacency list: candidates for each GT object with IoU >= threshold
    # Candidate order is IoU descending, with pred_id as deterministic tie-breaker
    adjacency: list[list[int]] = []
    for gt in sorted_gt:
        gt_box = gt["box_xyxy"]
        candidates = [
            p_idx for p_idx, pred in enumerate(predictions)
            if compute_iou(gt_box, pred["box_xyxy"]) >= match_iou_threshold
        ]
        candidates.sort(
            key=lambda j: (
                -compute_iou(gt_box, predictions[j]["box_xyxy"]),
                int(predictions[j].get("pred_id", j)),
            )
        )
        adjacency.append(candidates)

    # Maximum cardinality matching using augmenting paths (Hopcroft-Karp / Ford-Fulkerson)
    owners: dict[int, int] = {}  # pred_idx -> gt_idx

    def augment(u: int, visited: set[int]) -> bool:
        for v in adjacency[u]:
            if v in visited:
                continue
            visited.add(v)
            if v not in owners or augment(owners[v], visited):
                owners[v] = u
                return True
        return False

    for u in range(len(sorted_gt)):
        augment(u, set())

    # Map matched GT index to prediction index
    gt_to_pred: dict[int, int] = {u: v for v, u in owners.items()}
    matched_pred_indices: set[int] = set(owners.keys())

    for u, gt in enumerate(sorted_gt):
        gt_id = f"{image_id}:{gt['line_number']}"
        gt_box = gt["box_xyxy"]
        gt_cls = gt["class_id"]

        if u in gt_to_pred:
            pred_idx = gt_to_pred[u]
            matched_pred = predictions[pred_idx]
            match_iou = compute_iou(gt_box, matched_pred["box_xyxy"])

            if matched_pred["class_id"] == gt_cls:
                correct_count += 1
            else:
                errors.append({
                    "error_id": f"{gt_id}:wrong_class",
                    "reason": "wrong_class",
                    "image_id": image_id,
                    "image_rel": image_rel,
                    "gt_id": gt_id,
                    "line_number": gt["line_number"],
                    "image_sha256": image_sha,
                    "label_sha256": label_sha,
                    "gt_class_id": gt_cls,
                    "gt_class_name": gt["class_name"],
                    "gt_box_xyxy": gt_box,
                    "gt_box_xywh_norm": gt["box_xywh_norm"],
                    "min_side": gt["min_side"],
                    "size_bin": gt["size_bin"],
                    "matched_pred_index": pred_idx,
                    "pred_class_id": matched_pred["class_id"],
                    "pred_class_name": matched_pred["class_name"],
                    "pred_box_xyxy": matched_pred["box_xyxy"],
                    "confidence": float(matched_pred["conf"]),
                    "iou": round(float(match_iou), 4),
                })
        else:
            # Unmatched GT -> missed_head
            # Diagnostic overlap: best overlapping prediction among all predictions
            best_overlap_iou = 0.0
            best_overlap_pred: dict[str, Any] | None = None
            best_overlap_idx: int | None = None

            for p_idx, pred in enumerate(predictions):
                iou_val = compute_iou(gt_box, pred["box_xyxy"])
                if iou_val > best_overlap_iou:
                    best_overlap_iou = iou_val
                    best_overlap_pred = pred
                    best_overlap_idx = p_idx

            errors.append({
                "error_id": f"{gt_id}:missed_head",
                "reason": "missed_head",
                "image_id": image_id,
                "image_rel": image_rel,
                "gt_id": gt_id,
                "line_number": gt["line_number"],
                "image_sha256": image_sha,
                "label_sha256": label_sha,
                "gt_class_id": gt_cls,
                "gt_class_name": gt["class_name"],
                "gt_box_xyxy": gt_box,
                "gt_box_xywh_norm": gt["box_xywh_norm"],
                "min_side": gt["min_side"],
                "size_bin": gt["size_bin"],
                "matched_pred_index": best_overlap_idx if best_overlap_iou > 0.0 else None,
                "pred_class_id": best_overlap_pred["class_id"] if (best_overlap_iou > 0.0 and best_overlap_pred) else None,
                "pred_class_name": best_overlap_pred["class_name"] if (best_overlap_iou > 0.0 and best_overlap_pred) else None,
                "pred_box_xyxy": best_overlap_pred["box_xyxy"] if (best_overlap_iou > 0.0 and best_overlap_pred) else None,
                "confidence": float(best_overlap_pred["conf"]) if (best_overlap_iou > 0.0 and best_overlap_pred) else None,
                "iou": round(float(best_overlap_iou), 4) if best_overlap_iou > 0.0 else 0.0,
            })

    unreviewed_predictions: list[dict[str, Any]] = []
    for p_idx, pred in enumerate(predictions):
        if p_idx not in matched_pred_indices:
            max_iou = 0.0
            for gt in sorted_gt:
                iou = compute_iou(gt["box_xyxy"], pred["box_xyxy"])
                if iou > max_iou:
                    max_iou = iou
            unreviewed_predictions.append({
                "image_id": image_id,
                "image_rel": image_rel,
                "pred_index": p_idx,
                "class_id": pred["class_id"],
                "class_name": pred["class_name"],
                "box_xyxy": pred["box_xyxy"],
                "confidence": float(pred["conf"]),
                "max_gt_iou": round(float(max_iou), 4),
                "review_status": "unreviewed",
            })

    return errors, unreviewed_predictions, correct_count


def error_sort_key(error: dict[str, Any]) -> tuple[int, float, str]:
    """Deterministic sorting key for mined errors.

    wrong_class first by confidence descending, then tiny misses by min_side ascending.
    """
    reason = error["reason"]
    gt_id = str(error.get("gt_id", ""))
    if reason == "wrong_class":
        conf = float(error.get("confidence") or 0.0)
        return (0, -conf, gt_id)
    min_side = float(error.get("min_side") or 0.0)
    return (1, min_side, gt_id)


def rank_error_records(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically sort errors: wrong_class high-conf first, then tiny misses."""
    return sorted(errors, key=error_sort_key)


def generate_contact_sheets(
    crop_records: list[dict[str, Any]],
    crops_dir: Path,
    cols: int = 6,
    rows: int = 5,
    thumb_size: tuple[int, int] = (180, 180),
    banner_height: int = 70,
    spacing: int = 10,
) -> list[Path]:
    """Render 6x5 contact sheets for candidate review crops with ID/GT/error and pending status."""
    from PIL import Image, ImageDraw, ImageFont

    sheet_capacity = cols * rows
    total_crops = len(crop_records)
    num_sheets = math.ceil(total_crops / sheet_capacity) if total_crops > 0 else 0

    cell_w = thumb_size[0]
    cell_h = thumb_size[1] + banner_height
    sheet_w = cols * cell_w + (cols + 1) * spacing
    sheet_h = rows * cell_h + (rows + 1) * spacing

    font = ImageFont.load_default()
    generated_paths: list[Path] = []
    resample_filter = getattr(getattr(Image, "Resampling", None), "BILINEAR", getattr(Image, "BILINEAR", 2))

    for sheet_idx in range(num_sheets):
        start = sheet_idx * sheet_capacity
        end = min(total_crops, start + sheet_capacity)
        items = crop_records[start:end]

        sheet_img = Image.new("RGB", (sheet_w, sheet_h), color=(30, 30, 30))
        draw = ImageDraw.Draw(sheet_img)

        for cell_idx, item in enumerate(items):
            r = cell_idx // cols
            c = cell_idx % cols

            x0 = spacing + c * (cell_w + spacing)
            y0 = spacing + r * (cell_h + spacing)

            draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(45, 45, 45), outline=(70, 70, 70))

            crop_file = crops_dir / item["crop_filename"]
            if crop_file.is_file():
                try:
                    with Image.open(crop_file) as crop_im:
                        cw, ch = crop_im.size
                        scale = min(thumb_size[0] / max(cw, 1), thumb_size[1] / max(ch, 1))
                        nw = max(1, int(cw * scale))
                        nh = max(1, int(ch * scale))
                        resized = crop_im.resize((nw, nh), resample=resample_filter)
                        paste_x = x0 + (thumb_size[0] - nw) // 2
                        paste_y = y0 + (thumb_size[1] - nh) // 2
                        sheet_img.paste(resized, (paste_x, paste_y))
                except Exception:
                    draw.rectangle([x0, y0, x0 + thumb_size[0], y0 + thumb_size[1]], fill=(60, 20, 20))
                    draw.text((x0 + 10, y0 + 10), "Image Err", fill=(255, 100, 100), font=font)

            text_y0 = y0 + thumb_size[1] + 4
            draw.rectangle([x0, y0 + thumb_size[1], x0 + cell_w, y0 + cell_h], fill=(25, 25, 25))

            gt_id = str(item.get("source_gt_id", ""))
            short_id = gt_id if len(gt_id) <= 22 else f"...{gt_id[-19:]}"
            gt_label = str(item.get("inherited_label", ""))
            reason = str(item.get("reason", ""))
            size_bin = str(item.get("size_bin", ""))

            if reason == "wrong_class":
                conf = item.get("pred_confidence")
                conf_str = f"{conf:.2f}" if conf is not None else "N/A"
                err_text = f"wrong: {item.get('pred_class_name')} ({conf_str})"
                err_color = (255, 130, 130)
            else:
                min_s = item.get("min_side")
                min_str = f"{min_s:.0f}px" if min_s is not None else ""
                err_text = f"missed ({min_str})"
                err_color = (255, 210, 120)

            draw.text((x0 + 4, text_y0), f"ID: {short_id}", fill=(200, 200, 200), font=font)
            draw.text((x0 + 4, text_y0 + 15), f"GT: {gt_label} [{size_bin}]", fill=(100, 220, 255), font=font)
            draw.text((x0 + 4, text_y0 + 30), f"Err: {err_text}", fill=err_color, font=font)
            draw.text((x0 + 4, text_y0 + 45), "Status: pending", fill=(180, 180, 180), font=font)

        sheet_path = crops_dir / f"contact_sheet_{sheet_idx + 1:03d}.jpg"
        sheet_img.save(sheet_path, "JPEG", quality=90)
        generated_paths.append(sheet_path)

    return generated_paths


def export_review_crops(
    ranked_errors: list[dict[str, Any]],
    dataset_root: Path,
    output_crops_dir: Path,
    top_k: int = DEFAULT_TOP_K,
    context_fraction: float = 0.4,
) -> list[dict[str, Any]]:
    """Export at most top-k candidate review crops with expanded context.

    Each source object is included at most once. Labels are inherited and review_status='pending' ALWAYS.
    """
    from PIL import Image

    output_crops_dir.mkdir(parents=True, exist_ok=True)
    selected_errors = ranked_errors[:top_k]
    exported_records: list[dict[str, Any]] = []

    # Cache opened source images per batch/run to minimize disk reads
    for rank_idx, error in enumerate(selected_errors, 1):
        image_id = error["image_id"]
        rel_img = error.get("image_rel") or f"images/train/{image_id}.jpg"
        source_image_path = (dataset_root / rel_img).resolve()
        if not source_image_path.is_file():
            raise FileNotFoundError(f"Source train image missing for crop: {source_image_path}")

        gt_id = error["gt_id"]
        clean_slug = re.sub(r"[^a-zA-Z0-9_\-]", "_", f"{gt_id}_{error['reason']}")
        crop_filename = f"crop_{rank_idx:05d}_{clean_slug}.jpg"
        crop_target_path = output_crops_dir / crop_filename

        with Image.open(source_image_path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_w, img_h = img.size
            crop_box = expand_box_xyxy(error["gt_box_xyxy"], img_w, img_h, context_fraction=context_fraction)
            cropped_im = img.crop((crop_box[0], crop_box[1], crop_box[2], crop_box[3]))
            cropped_im.save(crop_target_path, "JPEG", quality=95)

        record = {
            "rank": rank_idx,
            "crop_filename": crop_filename,
            "source_image_id": image_id,
            "source_gt_id": gt_id,
            "source_line_number": error["line_number"],
            "inherited_class_id": error["gt_class_id"],
            "inherited_label": error["gt_class_name"],
            "review_status": "pending",  # ALWAYS pending
            "auto_approved": False,
            "reason": error["reason"],
            "gt_box_xyxy": error["gt_box_xyxy"],
            "crop_box_xyxy": crop_box,
            "min_side": error["min_side"],
            "size_bin": error["size_bin"],
            "pred_confidence": error.get("confidence"),
            "pred_class_name": error.get("pred_class_name"),
            "iou": error.get("iou"),
        }
        exported_records.append(record)

    manifest_path = output_crops_dir / "crops_manifest.json"
    manifest_path.write_text(json.dumps(exported_records, indent=2), encoding="utf-8")
    return exported_records


def run_mining(
    dataset: Path | str = DEFAULT_DATASET,
    weights: Path | str = "",
    model_name: str = "yolov8",
    output: Path | str = "",
    limit: int | None = None,
    device: str = DEFAULT_DEVICE,
    imgsz: int = DEFAULT_IMGSZ,
    confidence: float = DEFAULT_CONFIDENCE,
    batch: int = DEFAULT_BATCH,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Execute train detector error mining pipeline."""
    from ultralytics import YOLO

    dataset_path = Path(dataset).resolve()
    weights_path = Path(weights).resolve()
    if model_name not in VALID_MODELS:
        raise ValueError(f"--model must be one of {sorted(VALID_MODELS)}, got: {model_name}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    output_dir = validate_output_directory(output)
    output_dir.mkdir(parents=True, exist_ok=False)
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = dataset_path / "manifest.json"
    manifest_sha_before = sha256_file(manifest_path)
    weights_sha_before = sha256_file(weights_path)

    # Filter split == 'train' BEFORE opening any images or labels
    manifest_sha, train_rows = load_and_filter_manifest(manifest_path, dataset_path, limit=limit)
    if manifest_sha != manifest_sha_before:
        raise RuntimeError("Manifest SHA changed during validation")

    # Load YOLO model and verify ontology
    model = YOLO(str(weights_path))
    validate_model_ontology(model.names)

    predictions_file = output_dir / "predictions.jsonl"
    errors_file = output_dir / "errors.jsonl"
    unreviewed_file = output_dir / "unreviewed_predictions.jsonl"
    status_file = output_dir / "status.json"
    summary_file = output_dir / "summary.json"

    total_train = len(train_rows)
    all_errors: list[dict[str, Any]] = []
    total_gt_objects = 0
    total_correct = 0
    total_wrong_class = 0
    total_missed_head = 0
    total_unreviewed = 0

    size_bins_stats = {
        "wrong_class": {"<16": 0, "16-32": 0, ">=32": 0},
        "missed_head": {"<16": 0, "16-32": 0, ">=32": 0},
        "total_gt": {"<16": 0, "16-32": 0, ">=32": 0},
    }
    class_stats = {
        "hat": {"gt_count": 0, "correct": 0, "wrong_class": 0, "missed_head": 0},
        "person": {"gt_count": 0, "correct": 0, "wrong_class": 0, "missed_head": 0},
    }

    # Open files for streaming batch results
    with predictions_file.open("w", encoding="utf-8") as f_preds, \
         errors_file.open("w", encoding="utf-8") as f_errs, \
         unreviewed_file.open("w", encoding="utf-8") as f_unrev:

        for batch_start in range(0, total_train, batch):
            batch_rows = train_rows[batch_start : batch_start + batch]
            batch_image_paths = [str((dataset_path / r["image"]).resolve()) for r in batch_rows]

            # Batch inference with Ultralytics YOLO
            results = model.predict(
                source=batch_image_paths,
                imgsz=imgsz,
                conf=confidence,
                iou=DEFAULT_IOU,
                max_det=DEFAULT_MAX_DET,
                device=device,
                verbose=False,
            )

            for row, result in zip(batch_rows, results):
                image_id = row["id"]
                image_sha = row["sha256"]
                label_sha = row["label_sha256"]
                declared_w = int(row["width"])
                declared_h = int(row["height"])
                label_path = (dataset_path / row["label"]).resolve()

                gt_objects = parse_yolo_label(
                    label_path,
                    declared_w,
                    declared_h,
                    expected_class_counts=row.get("class_counts"),
                )

                # Extract prediction boxes
                preds: list[dict[str, Any]] = []
                if result.boxes is not None and len(result.boxes) > 0:
                    xyxy_arr = result.boxes.xyxy.cpu().numpy().tolist()
                    conf_arr = result.boxes.conf.cpu().numpy().tolist()
                    cls_arr = result.boxes.cls.cpu().numpy().astype(int).tolist()
                    for p_idx, (xyxy, conf_val, cls_val) in enumerate(zip(xyxy_arr, conf_arr, cls_arr)):
                        preds.append({
                            "pred_id": p_idx,
                            "box_xyxy": [round(float(v), 2) for v in xyxy],
                            "conf": round(float(conf_val), 4),
                            "class_id": int(cls_val),
                            "class_name": EXPECTED_CLASSES[int(cls_val)],
                        })

                # Stream raw per-image predictions
                f_preds.write(json.dumps({
                    "image_id": image_id,
                    "width": declared_w,
                    "height": declared_h,
                    "predictions": preds,
                }) + "\n")

                # Match predictions to GT heads
                errors, unreviewed, correct_cnt = match_predictions_to_gt(
                    gt_objects,
                    preds,
                    image_id,
                    image_sha,
                    label_sha,
                    match_iou_threshold=DEFAULT_MATCH_IOU,
                    image_rel=row.get("image", ""),
                )

                total_gt_objects += len(gt_objects)
                total_correct += correct_cnt
                total_unreviewed += len(unreviewed)

                for gt in gt_objects:
                    size_bins_stats["total_gt"][gt["size_bin"]] += 1
                    class_stats[gt["class_name"]]["gt_count"] += 1

                for err in errors:
                    all_errors.append(err)
                    f_errs.write(json.dumps(err) + "\n")
                    reason = err["reason"]
                    size_bin = err["size_bin"]
                    gt_cls_name = err["gt_class_name"]
                    if reason == "wrong_class":
                        total_wrong_class += 1
                        size_bins_stats["wrong_class"][size_bin] += 1
                        class_stats[gt_cls_name]["wrong_class"] += 1
                    else:
                        total_missed_head += 1
                        size_bins_stats["missed_head"][size_bin] += 1
                        class_stats[gt_cls_name]["missed_head"] += 1

                # Update correct count in class_stats
                # Note: correct = gt_count - wrong_class - missed_head
                for cls_k in ("hat", "person"):
                    cs = class_stats[cls_k]
                    cs["correct"] = cs["gt_count"] - cs["wrong_class"] - cs["missed_head"]

                for unrev in unreviewed:
                    f_unrev.write(json.dumps(unrev) + "\n")

            f_preds.flush()
            f_errs.flush()
            f_unrev.flush()

            # Update status.json as batches complete
            processed_so_far = min(total_train, batch_start + batch)
            status_data = {
                "status": "running",
                "total_train_images": total_train,
                "processed_images": processed_so_far,
                "total_gt_objects": total_gt_objects,
                "correct_count": total_correct,
                "wrong_class_count": total_wrong_class,
                "missed_head_count": total_missed_head,
                "unreviewed_predictions_count": total_unreviewed,
                "size_bins": size_bins_stats,
                "crops_exported": 0,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            status_file.write_text(json.dumps(status_data, indent=2), encoding="utf-8")

    # Rank errors: wrong_class first by conf desc, then tiny misses by min_side asc
    ranked_errors = rank_error_records(all_errors)

    # Export top-k candidate review crops
    exported_crops = export_review_crops(
        ranked_errors=ranked_errors,
        dataset_root=dataset_path,
        output_crops_dir=crops_dir,
        top_k=top_k,
        context_fraction=0.4,
    )

    # Generate 6x5 contact sheets
    contact_sheets = generate_contact_sheets(
        crop_records=exported_crops,
        crops_dir=crops_dir,
        cols=6,
        rows=5,
    )

    # Integrity verification: weight SHA and manifest SHA must not change
    manifest_sha_after = sha256_file(manifest_path)
    weights_sha_after = sha256_file(weights_path)
    if manifest_sha_before != manifest_sha_after:
        raise RuntimeError("Manifest SHA mismatch before and after run!")
    if weights_sha_before != weights_sha_after:
        raise RuntimeError("Weights SHA mismatch before and after run!")

    summary_data = {
        "status": "completed",
        "model": model_name,
        "weights": str(weights_path),
        "weights_sha256_before": weights_sha_before,
        "weights_sha256_after": weights_sha_after,
        "dataset": str(dataset_path),
        "dataset_manifest_sha256_before": manifest_sha_before,
        "dataset_manifest_sha256_after": manifest_sha_after,
        "imgsz": imgsz,
        "confidence_threshold": confidence,
        "iou_threshold": DEFAULT_IOU,
        "match_iou_threshold": DEFAULT_MATCH_IOU,
        "total_train_images": total_train,
        "processed_images": total_train,
        "limit": limit,
        "total_gt_objects": total_gt_objects,
        "error_counts": {
            "wrong_class": total_wrong_class,
            "missed_head": total_missed_head,
            "correct": total_correct,
        },
        "unreviewed_predictions_count": total_unreviewed,
        "size_bins": size_bins_stats,
        "class_breakdown": class_stats,
        "top_k_requested": top_k,
        "top_k_crops_exported": len(exported_crops),
        "contact_sheets_count": len(contact_sheets),
        "is_train_mining": True,
        "evaluation_claim": "TRAIN mining only, not evaluation or independent test; no claim of precision or recall.",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    summary_file.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

    # Update status to completed
    final_status = {
        "status": "completed",
        "total_train_images": total_train,
        "processed_images": total_train,
        "total_gt_objects": total_gt_objects,
        "correct_count": total_correct,
        "wrong_class_count": total_wrong_class,
        "missed_head_count": total_missed_head,
        "unreviewed_predictions_count": total_unreviewed,
        "size_bins": size_bins_stats,
        "crops_exported": len(exported_crops),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    status_file.write_text(json.dumps(final_status, indent=2), encoding="utf-8")

    return summary_data


def parse_args() -> argparse.Namespace:
    """Parse and strictly validate command line arguments."""
    parser = argparse.ArgumentParser(
        description="Mine train detector errors without evaluation claims.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET, help="Path to dataset root")
    parser.add_argument("--weights", type=str, required=True, help="Path to YOLO weights (.pt)")
    parser.add_argument("--model", type=str, required=True, choices=["yolov8", "yolo11"], help="Model type")
    parser.add_argument("--output", type=str, required=True, help="Output directory under runs/")
    parser.add_argument("--limit", type=int, default=None, help="Positive limit on train images")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Inference device (e.g. 0 or cpu)")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="Inference image size")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE, help="Confidence threshold")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH, help="Inference batch size")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Max candidate review crops to export")

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be a positive integer")
    if args.imgsz <= 0:
        raise ValueError("--imgsz must be a positive integer")
    if not (0.0 < args.confidence <= 1.0):
        raise ValueError("--confidence must be in (0, 1]")
    if args.batch <= 0:
        raise ValueError("--batch must be a positive integer")
    if args.top_k <= 0:
        raise ValueError("--top-k must be a positive integer")

    return args


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    summary = run_mining(
        dataset=args.dataset,
        weights=args.weights,
        model_name=args.model,
        output=args.output,
        limit=args.limit,
        device=args.device,
        imgsz=args.imgsz,
        confidence=args.confidence,
        batch=args.batch,
        top_k=args.top_k,
    )
    print(f"[mining] Completed train error mining: {summary['total_gt_objects']} GT objects, "
          f"{summary['error_counts']['wrong_class']} wrong_class, "
          f"{summary['error_counts']['missed_head']} missed_head, "
          f"{summary['top_k_crops_exported']} crops exported.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
