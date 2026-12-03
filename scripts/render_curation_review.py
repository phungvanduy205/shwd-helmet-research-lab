#!/usr/bin/env python3
"""render_curation_review.py - Local Pillow review-packet renderer.

Renders visual curation review packets from review queues without mutating
source queues, images, or labels. Produces original PNG, numbered overlay PNG,
and head atlas PNG for specified candidate records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageDraw, ImageFont

CLASS_MAP: Dict[int, str] = {
    0: "hat",
    1: "person",
}

CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (0, 220, 0),     # lime green for hat
    1: (240, 50, 50),   # vibrant coral/red for person
}

FALLBACK_COLOR: Tuple[int, int, int] = (255, 255, 0)

NEAREST_RESAMPLE = getattr(Image, "Resampling", Image).NEAREST


def get_text_size(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
) -> Tuple[int, int]:
    """Measure rendered text width and height across Pillow versions."""
    if hasattr(font, "getbbox"):
        bbox = font.getbbox(text)
        return max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    if hasattr(draw, "textbbox"):
        bbox = draw.textbbox((0, 0), text, font=font)
        return max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    if hasattr(draw, "textsize"):
        return draw.textsize(text, font=font)  # type: ignore[attr-defined]
    return max(1, len(text) * 7), 12



def compute_sha256(path: Path) -> str:
    """Calculate SHA-256 checksum of a file in 64KB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def is_hex_sha256(val: Any) -> bool:
    """Check if value is a 64-character hexadecimal SHA-256 string."""
    if not isinstance(val, str) or len(val) != 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in val)


def compute_mapped_boxes_sha256(mapped_boxes: Any) -> str:
    """Compute deterministic SHA-256 hex digest for mapped_boxes."""
    serialized = json.dumps(
        mapped_boxes,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def is_safe_id(val: Any) -> bool:
    """Check if record ID is safe against path traversal and special characters."""
    if not isinstance(val, str) or not val.strip():
        return False
    clean = val.strip()
    if clean != val:
        return False
    if clean in {".", ".."} or ".." in clean or clean.startswith(".") or clean.endswith("."):
        return False
    forbidden = ("/", "\\", ":", "*", "?", '"', "<", ">", "|", "\0", "\n", "\r", "\t")
    if any(c in clean for c in forbidden):
        return False
    p = Path(clean)
    if p.name != clean or p.is_absolute():
        return False
    return True


def validate_input_file(path: Path, description: str) -> Path:
    """Validate that path exists, is a regular file, and is not a symlink or directory."""
    raw_str = str(path)
    if os.path.islink(raw_str) or path.is_symlink():
        raise ValueError(f"{description} is a symlink (refusing symlink input): {path}")
    if not path.exists():
        raise FileNotFoundError(f"{description} does not exist: {path}")
    if path.is_dir():
        raise ValueError(f"{description} is a directory (must be regular file): {path}")
    if not path.is_file():
        raise ValueError(f"{description} is not a regular file: {path}")

    resolved = path.resolve()
    if os.path.islink(str(resolved)) or resolved.is_symlink():
        raise ValueError(f"{description} resolved path is a symlink (refusing symlink): {resolved}")
    if not resolved.is_file():
        raise ValueError(f"{description} resolved path must be a regular file: {resolved}")
    return resolved


def cleanup_staging(staging_dir: Path) -> None:
    """Safely remove staging directory and any written files using pathlib only."""
    if not staging_dir.exists():
        return
    for item in staging_dir.iterdir():
        if item.is_file():
            try:
                item.unlink(missing_ok=True)
            except OSError:
                pass
        elif item.is_dir():
            cleanup_staging(item)
    try:
        staging_dir.rmdir()
    except OSError:
        pass


def compute_pixel_box(
    bbox: Sequence[float],
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    """Convert normalized YOLO [cx, cy, w, h] to pixel [x1, y1, x2, y2].

    Calculates: x1 floor, y1 floor, x2 ceil, y2 ceil, clipped to [0, width] and [0, height].
    """
    cx, cy, bw, bh = bbox
    x1_raw = (cx - bw / 2.0) * width
    y1_raw = (cy - bh / 2.0) * height
    x2_raw = (cx + bw / 2.0) * width
    y2_raw = (cy + bh / 2.0) * height

    x1 = int(math.floor(x1_raw))
    y1 = int(math.floor(y1_raw))
    x2 = int(math.ceil(x2_raw))
    y2 = int(math.ceil(y2_raw))

    # Deterministic clipping to image boundary
    x1 = max(0, min(width, x1))
    y1 = max(0, min(height, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))

    return x1, y1, x2, y2


def render_overlay(
    orig_img: Image.Image,
    boxes_info: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    """Render full frame overlay at original resolution with numbered bounding boxes."""
    overlay = orig_img.copy()
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    for b in boxes_info:
        box_idx = b["box_index"]
        cid = b["class_id"]
        name = b["name"]
        color = CLASS_COLORS.get(cid, FALLBACK_COLOR)
        x1, y1, x2, y2 = b["pixel_bbox"]

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        label_text = f"#{box_idx} {name}"
        tw, th = get_text_size(draw, label_text, font)

        pad = 2
        badge_w = tw + 2 * pad
        badge_h = th + 2 * pad

        if y1 - badge_h >= 0:
            by1 = y1 - badge_h
        else:
            by1 = y1
        by2 = by1 + badge_h
        bx1 = x1
        bx2 = min(orig_img.width, bx1 + badge_w)

        draw.rectangle([bx1, by1, bx2, by2], fill=color)
        draw.text((bx1 + pad, by1 + pad), label_text, fill=(0, 0, 0), font=font)

    overlay.save(output_path, format="PNG")


def render_head_atlas(
    orig_img: Image.Image,
    boxes_info: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    """Render head atlas PNG with original crop + 35% context and numbered pixel boxes."""
    font = ImageFont.load_default()
    W, H = orig_img.size

    if not boxes_info:
        # Placeholder for records with 0 boxes
        placeholder = Image.new("RGB", (480, 120), color=(28, 28, 28))
        draw = ImageDraw.Draw(placeholder)
        draw.text((24, 50), "No mapped boxes present.", fill=(200, 200, 200), font=font)
        placeholder.save(output_path, format="PNG")
        return

    tiles: List[Image.Image] = []

    for b in boxes_info:
        box_idx = b["box_index"]
        cid = b["class_id"]
        name = b["name"]
        color = CLASS_COLORS.get(cid, FALLBACK_COLOR)
        x1, y1, x2, y2 = b["pixel_bbox"]

        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        # 35% context expansion around crop
        pad_x = int(round(0.35 * bw))
        pad_y = int(round(0.35 * bh))

        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(W, x2 + pad_x)
        crop_y2 = min(H, y2 + pad_y)

        if crop_x2 <= crop_x1:
            crop_x2 = min(W, crop_x1 + 1)
        if crop_y2 <= crop_y1:
            crop_y2 = min(H, crop_y1 + 1)

        crop = orig_img.crop((crop_x1, crop_y1, crop_x2, crop_y2))
        cw, ch = crop.size

        # May enlarge using nearest neighbor to expose source resolution
        target_min = 140
        if max(cw, ch) < target_min:
            scale = max(1, min(10, int(math.ceil(target_min / max(cw, ch)))))
        else:
            scale = 1

        if scale > 1:
            enlarged = crop.resize((cw * scale, ch * scale), resample=NEAREST_RESAMPLE)
        else:
            enlarged = crop.copy()

        # Draw bounding box inside enlarged crop
        bx1 = (x1 - crop_x1) * scale
        by1 = (y1 - crop_y1) * scale
        bx2 = (x2 - crop_x1) * scale
        by2 = (y2 - crop_y1) * scale

        draw_crop = ImageDraw.Draw(enlarged)
        draw_crop.rectangle([bx1, by1, bx2, by2], outline=color, width=2)

        # Numbered pixel bounding box in labels
        label_text = f"#{box_idx} {name} [{x1}, {y1}, {x2}, {y2}]"
        tw, th = get_text_size(draw_crop, label_text, font)

        header_h = th + 12
        tile_w = max(enlarged.width, tw + 20)
        tile_h = enlarged.height + header_h + 8

        tile = Image.new("RGB", (tile_w, tile_h), color=(24, 24, 24))
        tile_draw = ImageDraw.Draw(tile)

        # Header background and label
        tile_draw.rectangle([0, 0, tile_w, header_h], fill=(38, 38, 38))
        tile_draw.rectangle([6, 5, 14, header_h - 5], fill=color)
        tile_draw.text((20, (header_h - th) // 2), label_text, fill=(255, 255, 255), font=font)

        # Paste enlarged crop centered horizontally
        paste_x = (tile_w - enlarged.width) // 2
        paste_y = header_h + 4
        tile.paste(enlarged, (paste_x, paste_y))

        # Thin outer border around tile
        tile_draw.rectangle([0, 0, tile_w - 1, tile_h - 1], outline=(55, 55, 55), width=1)
        tiles.append(tile)

    num_tiles = len(tiles)
    ncols = min(3, num_tiles)
    nrows = math.ceil(num_tiles / ncols)

    col_widths = [0] * ncols
    row_heights = [0] * nrows

    for idx, tile in enumerate(tiles):
        c = idx % ncols
        r = idx // ncols
        col_widths[c] = max(col_widths[c], tile.width)
        row_heights[r] = max(row_heights[r], tile.height)

    margin = 16
    gutter = 12

    total_w = margin * 2 + sum(col_widths) + gutter * (ncols - 1)
    total_h = margin * 2 + sum(row_heights) + gutter * (nrows - 1)

    atlas = Image.new("RGB", (total_w, total_h), color=(14, 14, 14))

    x_offsets = [margin]
    for c in range(1, ncols):
        x_offsets.append(x_offsets[-1] + col_widths[c - 1] + gutter)

    y_offsets = [margin]
    for r in range(1, nrows):
        y_offsets.append(y_offsets[-1] + row_heights[r - 1] + gutter)

    for idx, tile in enumerate(tiles):
        c = idx % ncols
        r = idx // ncols
        atlas.paste(tile, (x_offsets[c], y_offsets[r]))

    atlas.save(output_path, format="PNG")


def render_curation_review(
    queue_path: Path,
    ids: Sequence[str],
    output_path: Path,
) -> Dict[str, Any]:
    """Validate all inputs upfront and render review packets for specified IDs."""
    # 1. Output destination check upfront BEFORE any work
    resolved_output = output_path.resolve()
    if resolved_output.exists():
        raise FileExistsError(
            f"Output directory already exists (refusing overwrite): {resolved_output}"
        )

    # 2. Validate requested IDs
    if not ids:
        raise ValueError("Requested IDs list cannot be empty.")

    cleaned_ids: List[str] = []
    seen_ids: Set[str] = set()
    for raw_id in ids:
        if not is_safe_id(raw_id):
            raise ValueError(f"Requested ID is empty, unsafe, or invalid: {raw_id!r}")
        if raw_id in seen_ids:
            raise ValueError(f"Duplicate requested ID provided: {raw_id!r}")
        seen_ids.add(raw_id)
        cleaned_ids.append(raw_id)

    # 3. Validate queue file
    resolved_queue = validate_input_file(queue_path, "Queue file")
    queue_sha256 = compute_sha256(resolved_queue)

    try:
        with open(resolved_queue, "r", encoding="utf-8") as f:
            queue_data = json.load(f)
    except Exception as exc:
        raise ValueError(f"Failed to parse queue JSON from {resolved_queue}: {exc}") from exc

    if not isinstance(queue_data, list):
        raise TypeError(f"Queue root must be a JSON array, got {type(queue_data).__name__}.")

    # 4. Index and validate all queue records fail-closed
    queue_records_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, rec in enumerate(queue_data):
        if not isinstance(rec, dict):
            raise TypeError(f"Queue record at index {idx} must be a JSON object.")
        if "id" not in rec:
            raise ValueError(f"Queue record at index {idx} missing required 'id'.")
        qid = rec["id"]
        if not is_safe_id(qid):
            raise ValueError(f"Queue record at index {idx} has invalid/unsafe 'id': {qid!r}.")
        if qid in queue_records_by_id:
            raise ValueError(f"Duplicate ID '{qid}' found in queue at index {idx}.")
        queue_records_by_id[qid] = rec

    # 5. Check all requested IDs exist in queue
    for qid in cleaned_ids:
        if qid not in queue_records_by_id:
            raise ValueError(f"Requested ID '{qid}' not found in review queue.")

    # 6. Deep validate all selected candidate records BEFORE any output creation
    queue_dir = resolved_queue.parent
    selected_records_validated: List[Dict[str, Any]] = []

    for qid in cleaned_ids:
        rec = queue_records_by_id[qid]

        # Resolve image path
        raw_img_path = None
        for k in ("resolved_image_path", "image_path", "image"):
            if k in rec and rec[k] is not None:
                raw_img_path = rec[k]
                break
        if not raw_img_path or not isinstance(raw_img_path, str) or not raw_img_path.strip():
            raise ValueError(f"Record '{qid}' missing image path ('resolved_image_path', 'image_path', or 'image').")

        img_p = Path(raw_img_path)
        if not img_p.is_absolute():
            candidate_queue = queue_dir / img_p
            candidate_cwd = img_p
            target_img = candidate_queue if candidate_queue.exists() else candidate_cwd
        else:
            target_img = img_p
        resolved_img = validate_input_file(target_img, f"Image for record '{qid}'")

        # Resolve label path
        raw_lbl_path = None
        for k in ("resolved_label_path", "label_path", "label"):
            if k in rec and rec[k] is not None:
                raw_lbl_path = rec[k]
                break
        if not raw_lbl_path or not isinstance(raw_lbl_path, str) or not raw_lbl_path.strip():
            raise ValueError(f"Record '{qid}' missing label path ('resolved_label_path', 'label_path', or 'label').")

        lbl_p = Path(raw_lbl_path)
        if not lbl_p.is_absolute():
            candidate_queue = queue_dir / lbl_p
            candidate_cwd = lbl_p
            target_lbl = candidate_queue if candidate_queue.exists() else candidate_cwd
        else:
            target_lbl = lbl_p
        resolved_lbl = validate_input_file(target_lbl, f"Label for record '{qid}'")

        # Hashes check
        file_sha = rec.get("file_sha256")
        if not is_hex_sha256(file_sha):
            raise ValueError(f"Record '{qid}' 'file_sha256' must be 64-char hex string, got {file_sha!r}.")
        actual_img_sha = compute_sha256(resolved_img)
        if actual_img_sha.lower() != file_sha.lower():
            raise ValueError(
                f"Image SHA-256 mismatch for record '{qid}': expected {file_sha}, computed {actual_img_sha}."
            )

        label_sha = rec.get("label_sha256")
        if not is_hex_sha256(label_sha):
            raise ValueError(f"Record '{qid}' 'label_sha256' must be 64-char hex string, got {label_sha!r}.")
        actual_lbl_sha = compute_sha256(resolved_lbl)
        if actual_lbl_sha.lower() != label_sha.lower():
            raise ValueError(
                f"Label SHA-256 mismatch for record '{qid}': expected {label_sha}, computed {actual_lbl_sha}."
            )

        # Dimensions check
        for dim_key in ("width", "height"):
            if dim_key not in rec:
                raise ValueError(f"Record '{qid}' missing '{dim_key}'.")
            val = rec[dim_key]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"Record '{qid}' invalid '{dim_key}': {val!r}.")

        width = rec["width"]
        height = rec["height"]

        # Open image to verify dimensions and convert to RGB
        try:
            with Image.open(resolved_img) as loaded_img:
                actual_w, actual_h = loaded_img.size
                orig_img = loaded_img.convert("RGB")
        except Exception as exc:
            raise ValueError(f"Failed to open/decode image for record '{qid}': {exc}") from exc

        if actual_w != width or actual_h != height:
            raise ValueError(
                f"Image dimensions mismatch for record '{qid}': "
                f"record specifies ({width}, {height}), actual image is ({actual_w}, {actual_h})."
            )

        # Mapped boxes check
        if "mapped_boxes" not in rec or not isinstance(rec["mapped_boxes"], list):
            raise TypeError(f"Record '{qid}' 'mapped_boxes' must be a list.")

        mb_sha = rec.get("mapped_boxes_sha256")
        if not is_hex_sha256(mb_sha):
            raise ValueError(f"Record '{qid}' 'mapped_boxes_sha256' must be 64-char hex string, got {mb_sha!r}.")
        expected_mb_sha = compute_mapped_boxes_sha256(rec["mapped_boxes"])
        if expected_mb_sha.lower() != mb_sha.lower():
            raise ValueError(
                f"mapped_boxes_sha256 mismatch for record '{qid}': "
                f"expected {mb_sha}, computed {expected_mb_sha}."
            )

        processed_boxes: List[Dict[str, Any]] = []
        for b_idx, box in enumerate(rec["mapped_boxes"]):
            if not isinstance(box, dict):
                raise TypeError(f"Record '{qid}' box {b_idx} must be a JSON object.")
            for fld in ("class_id", "name", "bbox"):
                if fld not in box:
                    raise ValueError(f"Record '{qid}' box {b_idx} missing '{fld}'.")

            cid = box["class_id"]
            if isinstance(cid, bool) or not isinstance(cid, int):
                raise TypeError(f"Record '{qid}' box {b_idx} 'class_id' must be integer, got {type(cid).__name__}.")
            if cid not in CLASS_MAP:
                raise ValueError(f"Record '{qid}' box {b_idx} invalid 'class_id' {cid!r} (must be 0 or 1).")

            name = box["name"]
            if not isinstance(name, str) or name != CLASS_MAP[cid]:
                raise ValueError(
                    f"Record '{qid}' box {b_idx} class/name mismatch: "
                    f"class_id={cid} but name={name!r} (expected {CLASS_MAP[cid]!r})."
                )

            bbox = box["bbox"]
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                raise ValueError(f"Record '{qid}' box {b_idx} bbox must be 4 elements, got {bbox!r}.")

            for c_val in bbox:
                if isinstance(c_val, bool) or not isinstance(c_val, (int, float)) or not math.isfinite(c_val):
                    raise ValueError(f"Record '{qid}' box {b_idx} bbox coordinate {c_val!r} is not a finite number.")

            cx, cy, bw, bh = bbox
            if bw <= 0.0 or bh <= 0.0:
                raise ValueError(f"Record '{qid}' box {b_idx} width/height must be positive, got bw={bw}, bh={bh}.")

            x1_norm = cx - bw / 2.0
            y1_norm = cy - bh / 2.0
            x2_norm = cx + bw / 2.0
            y2_norm = cy + bh / 2.0

            eps = 1e-7
            if x1_norm < -eps or y1_norm < -eps or x2_norm > 1.0 + eps or y2_norm > 1.0 + eps:
                raise ValueError(
                    f"Record '{qid}' box {b_idx} bbox extends outside normalized [0, 1]: "
                    f"[{x1_norm}, {y1_norm}, {x2_norm}, {y2_norm}] from bbox {bbox}."
                )

            px1, py1, px2, py2 = compute_pixel_box(bbox, width, height)
            processed_boxes.append({
                "box_index": b_idx + 1,  # deterministic 1-based order
                "class_id": cid,
                "name": name,
                "bbox": [float(v) for v in bbox],
                "pixel_bbox": [px1, py1, px2, py2],
            })

        selected_records_validated.append({
            "id": qid,
            "resolved_image_path": resolved_img,
            "resolved_label_path": resolved_lbl,
            "file_sha256": file_sha,
            "label_sha256": label_sha,
            "mapped_boxes_sha256": mb_sha,
            "width": width,
            "height": height,
            "orig_img": orig_img,
            "boxes": processed_boxes,
        })

    # ALL inputs validated BEFORE writing outputs.
    # Set up staging directory in output parent for atomic rename.
    staging_dir = resolved_output.parent / f"{resolved_output.name}.staging.{os.getpid()}"
    if staging_dir.exists():
        raise FileExistsError(
            f"Staging directory already exists (refusing overwrite): {staging_dir}"
        )

    try:
        staging_dir.mkdir(parents=True, exist_ok=False)

        manifest_records: List[Dict[str, Any]] = []

        for item in selected_records_validated:
            qid = item["id"]
            rec_dir = staging_dir / qid
            rec_dir.mkdir(parents=True, exist_ok=False)

            # 1. Original PNG (unaltered pixels after RGB conversion)
            orig_png_path = rec_dir / "original.png"
            item["orig_img"].save(orig_png_path, format="PNG")

            # 2. Numbered overlay PNG with class colors (no upscaling)
            overlay_png_path = rec_dir / "overlay.png"
            render_overlay(item["orig_img"], item["boxes"], overlay_png_path)

            # 3. Head atlas PNG with original crop + 35% context and numbered pixel boxes
            atlas_png_path = rec_dir / "atlas.png"
            render_head_atlas(item["orig_img"], item["boxes"], atlas_png_path)

            manifest_records.append({
                "id": qid,
                "status": "REVIEW_PENDING",
                "accepted": False,
                "project_split": None,
                "file_sha256": item["file_sha256"],
                "label_sha256": item["label_sha256"],
                "mapped_boxes_sha256": item["mapped_boxes_sha256"],
                "input_hashes": {
                    "file_sha256": item["file_sha256"],
                    "label_sha256": item["label_sha256"],
                    "mapped_boxes_sha256": item["mapped_boxes_sha256"],
                },
                "width": item["width"],
                "height": item["height"],
                "image_path": str(item["resolved_image_path"]),
                "label_path": str(item["resolved_label_path"]),
                "resolved_image_path": str(item["resolved_image_path"]),
                "resolved_label_path": str(item["resolved_label_path"]),
                "paths": {
                    "original": f"{qid}/original.png",
                    "overlay": f"{qid}/overlay.png",
                    "atlas": f"{qid}/atlas.png",
                },
                "boxes": item["boxes"],
            })

        # 4. Write manifest.json
        manifest_data: Dict[str, Any] = {
            "status": "REVIEW_PENDING",
            "accepted": False,
            "project_split": None,
            "queue_path": str(resolved_queue),
            "queue_sha256": queue_sha256,
            "input_hashes": {
                "queue_sha256": queue_sha256,
            },
            "requested_ids": cleaned_ids,
            "records": manifest_records,
        }

        manifest_file = staging_dir / "manifest.json"
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2, ensure_ascii=False)
            f.write("\n")

        # Final check before atomic rename
        if resolved_output.exists():
            raise FileExistsError(
                f"Output directory appeared during build (refusing overwrite): {resolved_output}"
            )

        staging_dir.rename(resolved_output)

        total_boxes = sum(len(r["boxes"]) for r in selected_records_validated)
        summary_result: Dict[str, Any] = {
            "status": "REVIEW_PENDING",
            "accepted": False,
            "project_split": None,
            "output_path": str(resolved_output),
            "queue_path": str(resolved_queue),
            "queue_sha256": queue_sha256,
            "images_rendered": len(selected_records_validated),
            "total_boxes": total_boxes,
            "requested_ids": cleaned_ids,
        }
        return summary_result

    except Exception:
        cleanup_staging(staging_dir)
        raise


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Render visual curation review packets from review queue."
    )
    parser.add_argument(
        "--queue",
        required=True,
        type=Path,
        help="Path to review queue JSON file.",
    )
    parser.add_argument(
        "--ids",
        required=True,
        nargs="+",
        type=str,
        help="One or more record IDs to render.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory path (must not exist).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    args = parse_args(argv)
    try:
        summary = render_curation_review(
            queue_path=args.queue,
            ids=args.ids,
            output_path=args.output,
        )
        sys.stdout.write(
            f"Rendered curation review packet: {summary['images_rendered']} image(s), "
            f"{summary['total_boxes']} box(es) to {args.output} (status: REVIEW_PENDING)\n"
        )
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())

