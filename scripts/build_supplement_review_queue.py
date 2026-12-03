#!/usr/bin/env python3
"""build_supplement_review_queue.py - Conservative supplement review queue builder CLI.

Audits candidate catalogs against an existing dataset manifest, detects exact
duplicates (file SHA-256 and decoded RGB hash) and near duplicates (63-bit normal
and horizontal mirror DCT pHash <= threshold), clusters remaining candidates
transitively, and generates a visual review queue with contact sheets.

Never accepts or merges candidates automatically into training splits.
All candidates remain strictly NOT_READY_FOR_TRAINING with project_split: null.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SAFE_ID_REGEX = re.compile(r"^[A-Za-z0-9_\-]+$")
WINDOWS_RESERVED_NAMES = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})
BOX_TOLERANCE: float = 1e-5
SMALL_HEAD_MAX_PIXEL_AREA: float = 1024.0


def is_safe_id(cid: Any) -> bool:
    """Validate safe ASCII identifier with Windows device and traversal protections."""
    if not isinstance(cid, str):
        return False
    if not cid or len(cid) > 128:
        return False
    if not SAFE_ID_REGEX.match(cid):
        return False
    base = cid.split(".")[0].lower()
    if base in WINDOWS_RESERVED_NAMES:
        return False
    if ".." in cid or "/" in cid or "\\" in cid:
        return False
    return True


def sha256_file(path: Path) -> str:
    """Calculate SHA256 checksum of a file in 64KB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_fingerprint(path: Path) -> Dict[str, Any]:
    """Compute SHA256, decoded RGB hash with dimensions, and 63-bit DCT pHash normal & mirror."""
    if not path.is_file():
        raise ValueError(f"Image file not found: {path}")
    if path.is_symlink():
        raise ValueError(f"Image file must not be a symlink: {path}")

    blob = path.read_bytes()
    sha256 = hashlib.sha256(blob).hexdigest()

    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            rgb_im = im.convert("RGB")
            w, h = rgb_im.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid image dimensions {w}x{h}: {path}")
            rgb_raw = rgb_im.tobytes()
            rgb_header = f"{w}x{h}:".encode("ascii")
            rgb_hash = hashlib.sha256(rgb_header + rgb_raw).hexdigest()

            gray_im = im.convert("L")
            small = np.array(gray_im.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Failed to decode image {path}: {exc}") from exc

    # 63-bit DCT pHash normal
    dct = cv2.dct(small)[:8, :8].flatten()[1:]
    bits = dct > np.median(dct)
    phash = int.from_bytes(np.packbits(bits).tobytes(), "big")

    # 63-bit DCT pHash horizontal mirror
    small_m = np.ascontiguousarray(np.fliplr(small))
    dct_m = cv2.dct(small_m)[:8, :8].flatten()[1:]
    bits_m = dct_m > np.median(dct_m)
    phash_mirror = int.from_bytes(np.packbits(bits_m).tobytes(), "big")

    return {
        "path": path.resolve().as_posix(),
        "sha256": sha256,
        "rgb_hash": rgb_hash,
        "phash": phash,
        "phash_mirror": phash_mirror,
        "width": w,
        "height": h,
        "bytes": len(blob),
    }


def to_int_hash(val: Any) -> int:
    """Convert int or hex/decimal string to integer hash representation."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str):
        v = val.strip()
        if v.startswith(("0x", "0X")):
            return int(v, 16)
        return int(v, 10)
    raise ValueError(f"Invalid integer hash value: {val!r}")


def is_near_phash(p1: int, p1_m: int, p2: int, p2_m: int, threshold: int = 8) -> bool:
    """Check if two images are near duplicates using normal and mirror 63-bit DCT pHash."""
    if (p1 ^ p2).bit_count() <= threshold:
        return True
    if (p1_m ^ p2).bit_count() <= threshold:
        return True
    if (p1 ^ p2_m).bit_count() <= threshold:
        return True
    if (p1_m ^ p2_m).bit_count() <= threshold:
        return True
    return False


def min_phash_distance(p1: int, p1_m: int, p2: int, p2_m: int) -> int:
    """Compute the minimum Hamming distance across normal and mirror pHash combinations."""
    return min(
        (p1 ^ p2).bit_count(),
        (p1_m ^ p2).bit_count(),
        (p1 ^ p2_m).bit_count(),
        (p1_m ^ p2_m).bit_count(),
    )


class IndexDisjointSet:
    """Disjoint Set Union (DSU) where the root is always the deterministic lowest index."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, i: int) -> int:
        path: List[int] = []
        while self.parent[i] != i:
            path.append(i)
            i = self.parent[i]
        for node in path:
            self.parent[node] = i
        return i

    def union(self, a: int, b: int) -> None:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            if root_a < root_b:
                self.parent[root_b] = root_a
            else:
                self.parent[root_a] = root_b


def validate_box_coords(xc: float, yc: float, w: float, h: float, tol: float = BOX_TOLERANCE) -> None:
    """Validate normalized positive finite bounding box coordinates within [0, 1]."""
    if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(w) and math.isfinite(h)):
        raise ValueError(f"Non-finite bounding box coordinate: xc={xc}, yc={yc}, w={w}, h={h}")
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"Non-positive bounding box dimensions: w={w}, h={h}")

    xmin = xc - (w / 2.0)
    xmax = xc + (w / 2.0)
    ymin = yc - (h / 2.0)
    ymax = yc + (h / 2.0)

    for coord_val in (xmin, xmax, ymin, ymax, xc, yc):
        if coord_val < -tol or coord_val > 1.0 + tol:
            raise ValueError(f"Bounding box coordinate out of normalized bounds [0, 1]: {coord_val}")
    if xmin >= xmax or ymin >= ymax:
        raise ValueError(f"Degenerate bounding box: xmin={xmin}, xmax={xmax}, ymin={ymin}, ymax={ymax}")


def parse_box_class(raw_class: Any) -> int:
    """Parse and validate head-only class ID (must be 0 for hat or 1 for person/no_helmet)."""
    if isinstance(raw_class, bool):
        raise ValueError(f"Boolean class identifier is invalid: {raw_class}")
    if isinstance(raw_class, int):
        cid = raw_class
    elif isinstance(raw_class, str) and re.fullmatch(r"[01]", raw_class.strip()):
        cid = int(raw_class.strip())
    else:
        raise ValueError(f"Invalid class identifier: {raw_class}")

    if cid not in (0, 1):
        raise ValueError(f"Head-only target class must be 0 (hat) or 1 (person), got: {cid}")
    return cid


def check_small_head_boxes(cand: Dict[str, Any], max_area: float = SMALL_HEAD_MAX_PIXEL_AREA) -> Dict[str, Any]:
    """Calculate small head instances where bounding box pixel area <= max_area."""
    w_px = float(cand["width"])
    h_px = float(cand["height"])
    small_boxes_c0 = 0
    small_boxes_c1 = 0
    small_boxes_total = 0

    for box in cand.get("mapped_boxes", []):
        _, _, bw, bh = box["bbox"]
        box_area = (bw * w_px) * (bh * h_px)
        if box_area <= max_area:
            small_boxes_total += 1
            cid = box.get("class_id", box.get("class", 0))
            if cid == 0:
                small_boxes_c0 += 1
            else:
                small_boxes_c1 += 1

    return {
        "has_small_head": small_boxes_total > 0,
        "small_boxes_total": small_boxes_total,
        "small_boxes_c0": small_boxes_c0,
        "small_boxes_c1": small_boxes_c1,
    }


def extract_candidate_paths(rec: Dict[str, Any], catalog_parent: Path) -> Tuple[Path, Optional[Path]]:
    """Extract and resolve candidate image and label paths against catalog parent directory only."""
    raw_img = (
        rec.get("resolved_image_path")
        or rec.get("image_path")
        or rec.get("image")
        or rec.get("file_path")
    )
    if not raw_img or not isinstance(raw_img, str) or not raw_img.strip():
        raise ValueError(f"Record {rec.get('id', 'UNKNOWN')} missing image path")

    img_p = Path(raw_img.strip())
    if not img_p.is_absolute():
        img_p = (catalog_parent / img_p).resolve()
    else:
        img_p = img_p.resolve()

    raw_lbl = (
        rec.get("resolved_label_path")
        or rec.get("label_path")
        or rec.get("label")
    )
    lbl_p = None
    if raw_lbl and isinstance(raw_lbl, str) and raw_lbl.strip():
        lbl_p = Path(raw_lbl.strip())
        if not lbl_p.is_absolute():
            lbl_p = (catalog_parent / lbl_p).resolve()
        else:
            lbl_p = lbl_p.resolve()

    return img_p, lbl_p


def load_and_verify_existing_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load existing manifest JSON array, verify non-empty, and compute fresh fingerprints fail-closed."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Existing manifest file missing: {manifest_path}")
    if manifest_path.is_symlink():
        raise ValueError(f"Existing manifest must not be a symlink: {manifest_path}")

    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse existing manifest JSON: {exc}") from exc

    if not isinstance(raw_manifest, list):
        raise ValueError(f"Existing manifest must be a JSON array, got {type(raw_manifest).__name__}")
    if len(raw_manifest) == 0:
        raise ValueError("Existing manifest is empty; non-empty JSON array required")

    existing_records: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for idx, item in enumerate(raw_manifest):
        if not isinstance(item, dict):
            raise ValueError(f"Existing manifest item at index {idx} is not a dictionary: {item!r}")

        rec_id = item.get("id")
        if not rec_id or not isinstance(rec_id, str) or not rec_id.strip():
            raise ValueError(f"Existing manifest item {idx} missing valid non-empty 'id'")
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate id in existing manifest: {rec_id}")
        seen_ids.add(rec_id)

        raw_img = item.get("image") or item.get("image_path")
        if not raw_img or not isinstance(raw_img, str) or not raw_img.strip():
            raise ValueError(f"Existing record '{rec_id}' missing 'image' path")

        img_p = Path(raw_img.strip())
        if not img_p.is_absolute():
            img_p = (manifest_path.parent / img_p).resolve()
        else:
            img_p = img_p.resolve()

        if not img_p.is_file() or img_p.is_symlink():
            raise FileNotFoundError(f"Existing manifest image missing or symlink (fail-closed): {img_p}")

        split = str(item.get("split", "unknown"))

        # Compute fresh fingerprint fail-closed; do not blindly trust stored phashes
        fp = compute_fingerprint(img_p)

        expected_sha = item.get("sha256") or item.get("file_sha256")
        if expected_sha:
            if fp["sha256"].lower() != str(expected_sha).strip().lower():
                raise ValueError(
                    f"Existing record '{rec_id}' image SHA256 mismatch: "
                    f"manifest={expected_sha}, computed={fp['sha256']}"
                )

        existing_records.append({
            "id": rec_id,
            "split": split,
            "image_path": str(img_p),
            "sha256": fp["sha256"],
            "rgb_hash": fp["rgb_hash"],
            "phash": fp["phash"],
            "phash_mirror": fp["phash_mirror"],
            "width": fp["width"],
            "height": fp["height"],
        })

    return existing_records


def load_and_verify_catalogs(catalog_paths: List[Path]) -> List[Dict[str, Any]]:
    """Load candidate catalog JSON arrays, strictly verifying hashes, paths, and bounding boxes."""
    if not catalog_paths:
        raise ValueError("No catalogs provided; at least one --catalog argument is required")

    all_candidates: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for cat_path in catalog_paths:
        cat_p = cat_path.resolve()
        if not cat_p.is_file():
            raise FileNotFoundError(f"Catalog file not found: {cat_p}")
        if cat_p.is_symlink():
            raise ValueError(f"Catalog file must not be a symlink: {cat_p}")

        try:
            raw_catalog = json.loads(cat_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to parse catalog JSON from {cat_p}: {exc}") from exc

        if not isinstance(raw_catalog, list):
            raise ValueError(f"Catalog {cat_p} must be a JSON array, got {type(raw_catalog).__name__}")

        for idx, rec in enumerate(raw_catalog):
            if not isinstance(rec, dict):
                raise ValueError(f"Catalog {cat_p.name} item at index {idx} is not a dictionary: {rec!r}")

            cid = rec.get("id")
            if not is_safe_id(cid):
                raise ValueError(f"Catalog {cat_p.name} item {idx} has invalid or unsafe candidate ID: {cid!r}")
            if cid in seen_ids:
                raise ValueError(f"Duplicate candidate ID across catalogs: {cid}")
            seen_ids.add(cid)

            img_p, lbl_p = extract_candidate_paths(rec, cat_p.parent)
            if not img_p.is_file() or img_p.is_symlink():
                raise FileNotFoundError(f"Candidate '{cid}' image missing or symlink: {img_p}")
            if img_p.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"Candidate '{cid}' has unsupported image extension: {img_p.suffix}")

            # Compute current image hashes locally; do not trust stale catalogs
            fp = compute_fingerprint(img_p)
            expected_sha = rec.get("file_sha256") or rec.get("sha256")
            if expected_sha:
                if str(expected_sha).strip().lower() != fp["sha256"].lower():
                    raise ValueError(
                        f"Image SHA-256 mismatch for candidate '{cid}': "
                        f"catalog={expected_sha}, computed={fp['sha256']}. Stale catalog rejected."
                    )

            # Bounding box extraction: never read source label file if mapped_boxes provided
            raw_mapped_boxes = rec.get("mapped_boxes")
            mapped_boxes: List[Dict[str, Any]] = []

            if raw_mapped_boxes is not None:
                if not isinstance(raw_mapped_boxes, list):
                    raise ValueError(f"Candidate '{cid}' mapped_boxes must be a list, got {type(raw_mapped_boxes).__name__}")
                for b_idx, box in enumerate(raw_mapped_boxes):
                    if not isinstance(box, dict):
                        raise ValueError(f"Candidate '{cid}' mapped box {b_idx} is not a dictionary")
                    raw_cls = box.get("class_id", box.get("class"))
                    if raw_cls is None:
                        raise ValueError(f"Candidate '{cid}' mapped box {b_idx} missing class_id")
                    c_id = parse_box_class(raw_cls)
                    raw_bbox = box.get("bbox")
                    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
                        raise ValueError(f"Candidate '{cid}' mapped box {b_idx} bbox must be 4 floats")
                    xc, yc, bw, bh = (float(v) for v in raw_bbox)
                    validate_box_coords(xc, yc, bw, bh)
                    mapped_boxes.append({
                        "class_id": c_id,
                        "name": "hat" if c_id == 0 else "person",
                        "bbox": [xc, yc, bw, bh],
                    })
            else:
                # Read YOLO label locally (read-only, never mutate)
                if lbl_p is None:
                    raise ValueError(f"Candidate '{cid}' has neither mapped_boxes nor label path")
                if not lbl_p.is_file() or lbl_p.is_symlink():
                    raise FileNotFoundError(f"Candidate '{cid}' label file missing or symlink: {lbl_p}")

                lbl_text = lbl_p.read_text(encoding="utf-8")
                lines = [line.strip() for line in lbl_text.splitlines() if line.strip()]
                for l_idx, line in enumerate(lines, 1):
                    tokens = line.split()
                    if len(tokens) != 5:
                        raise ValueError(f"Candidate '{cid}' label line {l_idx} expected 5 tokens: {line}")
                    c_id = parse_box_class(tokens[0])
                    xc, yc, bw, bh = (float(v) for v in tokens[1:])
                    validate_box_coords(xc, yc, bw, bh)
                    mapped_boxes.append({
                        "class_id": c_id,
                        "name": "hat" if c_id == 0 else "person",
                        "bbox": [xc, yc, bw, bh],
                    })

            if len(mapped_boxes) < 1:
                raise ValueError(f"Candidate '{cid}' has 0 target boxes; at least 1 required")

            hat_count = sum(1 for b in mapped_boxes if b["class_id"] == 0)
            person_count = sum(1 for b in mapped_boxes if b["class_id"] == 1)

            # Preserve all source metadata from catalog record
            cand_entry = dict(rec)
            cand_entry.update({
                "id": cid,
                "image_path": str(img_p),
                "label_path": str(lbl_p) if lbl_p else None,
                "source_image": str(img_p),
                "source_label": str(lbl_p) if lbl_p else None,
                "source_catalog": cat_p.name,
                "source_catalog_path": str(cat_p),
                "file_sha256": fp["sha256"],
                "rgb_hash": fp["rgb_hash"],
                "phash": fp["phash"],
                "phash_mirror": fp["phash_mirror"],
                "width": fp["width"],
                "height": fp["height"],
                "bytes": fp["bytes"],
                "mapped_boxes": mapped_boxes,
                "mapped_class_counts": {"0": hat_count, "1": person_count},
                "total_mapped_boxes": len(mapped_boxes),
            })
            all_candidates.append(cand_entry)

    return all_candidates


def generate_contact_sheets(
    queue_records: List[Dict[str, Any]],
    output_dir: Path,
) -> Tuple[List[Dict[str, Any]], int]:
    """Generate 4x4 contact sheet pages (360x280 per cell) with boxes, title, index, and color legend."""
    sheets_dir = output_dir / "contact-sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    cell_w, cell_h = 360, 280
    cols, rows = 4, 4
    cells_per_page = cols * rows
    header_h = 60
    sheet_w = cols * cell_w
    sheet_h = header_h + rows * cell_h

    total_items = len(queue_records)
    total_pages = (total_items + cells_per_page - 1) // cells_per_page if total_items > 0 else 0

    index_entries: List[Dict[str, Any]] = []

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for page_idx in range(total_pages):
        start_idx = page_idx * cells_per_page
        end_idx = min(start_idx + cells_per_page, total_items)
        page_items = queue_records[start_idx:end_idx]

        sheet_img = Image.new("RGB", (sheet_w, sheet_h), color=(14, 14, 18))
        draw_sheet = ImageDraw.Draw(sheet_img)

        # Header title with explicit PENDING notice
        title_str = (
            f"PENDING SUPPLEMENT REVIEW QUEUE -- PAGE {page_idx + 1}/{total_pages} "
            f"(ITEMS {start_idx + 1}-{end_idx} OF {total_items}) -- STATUS: NOT_READY_FOR_TRAINING"
        )
        draw_sheet.text((20, 12), title_str, fill=(255, 255, 255), font=font)

        # Color legend
        draw_sheet.text((20, 34), "COLOR LEGEND: ", fill=(200, 200, 200), font=font)
        draw_sheet.text((115, 34), "[CLASS 0 / HAT: GREEN]", fill=(0, 255, 0), font=font)
        draw_sheet.text((310, 34), "[CLASS 1 / PERSON: RED]", fill=(255, 80, 80), font=font)
        draw_sheet.text((515, 34), "| ALL GATES PENDING REVIEW (NOT READY FOR TRAINING)", fill=(255, 215, 0), font=font)

        # Header divider line
        draw_sheet.line([(0, header_h - 1), (sheet_w, header_h - 1)], fill=(50, 50, 60), width=1)

        # Draw 4x4 cells
        for slot_idx in range(cells_per_page):
            r = slot_idx // cols
            c = slot_idx % cols
            cx_pos = c * cell_w
            cy_pos = header_h + r * cell_h
            item_global_idx = start_idx + slot_idx

            if slot_idx < len(page_items):
                cand = page_items[slot_idx]
                cell_img = Image.new("RGB", (cell_w, cell_h), color=(18, 18, 22))

                thumb_max_w, thumb_max_h = 360, 230
                try:
                    with Image.open(cand["image_path"]) as src_im:
                        src_im = ImageOps.exif_transpose(src_im)
                        rgb_im = src_im.convert("RGB")
                        im_w, im_h = rgb_im.size
                        scale = min(thumb_max_w / im_w, thumb_max_h / im_h)
                        new_w = max(1, int(round(im_w * scale)))
                        new_h = max(1, int(round(im_h * scale)))
                        resized = rgb_im.resize((new_w, new_h), Image.Resampling.BILINEAR)

                        off_x = (thumb_max_w - new_w) // 2
                        off_y = (thumb_max_h - new_h) // 2
                        cell_img.paste(resized, (off_x, off_y))

                        draw_cell = ImageDraw.Draw(cell_img)
                        for box in cand["mapped_boxes"]:
                            xc, yc, bw, bh = box["bbox"]
                            b_cls = box.get("class_id", box.get("class", 0))
                            bx1 = (xc - bw / 2.0) * new_w + off_x
                            bx2 = (xc + bw / 2.0) * new_w + off_x
                            by1 = (yc - bh / 2.0) * new_h + off_y
                            by2 = (yc + bh / 2.0) * new_h + off_y

                            bx1 = max(0, min(thumb_max_w - 1, bx1))
                            by1 = max(0, min(thumb_max_h - 1, by1))
                            bx2 = max(0, min(thumb_max_w - 1, bx2))
                            by2 = max(0, min(thumb_max_h - 1, by2))
                            if bx2 < bx1:
                                bx1, bx2 = bx2, bx1
                            if by2 < by1:
                                by1, by2 = by2, by1

                            box_col = (0, 255, 0) if b_cls == 0 else (255, 50, 50)
                            draw_cell.rectangle([bx1, by1, bx2, by2], outline=box_col, width=2)
                except Exception as exc:
                    draw_cell = ImageDraw.Draw(cell_img)
                    draw_cell.text((10, 100), f"Error loading image: {exc}", fill=(255, 80, 80), font=font)

                # Info bar area at bottom of cell: 360 x 50
                draw_cell = ImageDraw.Draw(cell_img)
                draw_cell.rectangle([0, 230, cell_w, cell_h], fill=(28, 28, 34))
                draw_cell.line([(0, 230), (cell_w, 230)], fill=(50, 50, 60), width=1)

                c0 = cand["mapped_class_counts"]["0"]
                c1 = cand["mapped_class_counts"]["1"]
                cid_display = cand["id"]
                if len(cid_display) > 36:
                    cid_display = cid_display[:33] + "..."

                draw_cell.text((6, 233), f"#{item_global_idx + 1}: {cid_display}", fill=(240, 240, 240), font=font)
                draw_cell.text((6, 248), f"hat(0): {c0} | person(1): {c1} | total: {c0 + c1}", fill=(180, 220, 180), font=font)
                src_cat = cand.get("source_catalog", "")
                draw_cell.text((6, 263), f"PENDING REVIEW | {src_cat}", fill=(240, 200, 80), font=font)

                sheet_img.paste(cell_img, (cx_pos, cy_pos))

                index_entries.append({
                    "page_index": page_idx,
                    "page_filename": f"page-{page_idx:03d}.jpg",
                    "page_file_path": f"contact-sheets/page-{page_idx:03d}.jpg",
                    "row": r,
                    "column": c,
                    "cell_index": slot_idx,
                    "item_index": item_global_idx,
                    "is_empty": False,
                    "candidate_id": cand["id"],
                    "source_image": cand["image_path"],
                    "class_counts": cand["mapped_class_counts"],
                    "total_boxes": cand["total_mapped_boxes"],
                })
            else:
                # Empty cell on trailing page
                empty_cell = Image.new("RGB", (cell_w, cell_h), color=(12, 12, 16))
                draw_empty = ImageDraw.Draw(empty_cell)
                draw_empty.text((cell_w // 2 - 25, cell_h // 2 - 5), "[EMPTY]", fill=(60, 60, 70), font=font)
                sheet_img.paste(empty_cell, (cx_pos, cy_pos))

                index_entries.append({
                    "page_index": page_idx,
                    "page_filename": f"page-{page_idx:03d}.jpg",
                    "page_file_path": f"contact-sheets/page-{page_idx:03d}.jpg",
                    "row": r,
                    "column": c,
                    "cell_index": slot_idx,
                    "item_index": None,
                    "is_empty": True,
                    "candidate_id": None,
                    "source_image": None,
                    "class_counts": None,
                    "total_boxes": 0,
                })

            # Cell outline
            draw_sheet.rectangle([cx_pos, cy_pos, cx_pos + cell_w - 1, cy_pos + cell_h - 1], outline=(40, 40, 50), width=1)

        page_file = sheets_dir / f"page-{page_idx:03d}.jpg"
        sheet_img.save(page_file, "JPEG", quality=85)

    return index_entries, total_pages


def build_review_queue(
    catalog_paths: List[Path],
    existing_manifest_path: Path,
    output_path: Path,
    threshold: int = 8,
) -> Dict[str, Any]:
    """Execute conservative review queue build with multi-stage deduplication and contact sheets."""
    # Preflight check: refuse overwrite
    final_output = output_path.resolve()
    if final_output.exists():
        raise FileExistsError(f"Output path already exists (refusing overwrite): {final_output}")

    staging_path = final_output.parent / f"{final_output.name}.staging.{os.getpid()}"
    if staging_path.exists():
        raise FileExistsError(f"Staging path already exists (refusing overwrite): {staging_path}")

    # Evidence binding hashes
    manifest_sha = sha256_file(existing_manifest_path)
    catalogs_evidence = [
        {
            "path": str(p.resolve()),
            "filename": p.name,
            "sha256": sha256_file(p.resolve()),
        }
        for p in catalog_paths
    ]

    # Load existing manifest fail-closed
    existing_records = load_and_verify_existing_manifest(existing_manifest_path)

    # Load catalogs in deterministic CLI order
    all_candidates = load_and_verify_catalogs(catalog_paths)

    # Fast lookup sets and maps for existing dataset
    existing_by_sha = {e["sha256"]: e for e in existing_records}
    existing_by_rgb = {e["rgb_hash"]: e for e in existing_records}

    # Phase 1: Deduplicate candidates against existing records
    held_records: List[Dict[str, Any]] = []
    remaining_candidates: List[Dict[str, Any]] = []
    held_existing_reasons: Dict[str, int] = collections.defaultdict(int)

    for cand in all_candidates:
        sha = cand["file_sha256"]
        rgb = cand["rgb_hash"]
        p_n = cand["phash"]
        p_m = cand["phash_mirror"]

        matched_existing = None
        reason = None
        min_dist = None

        if sha in existing_by_sha:
            matched_existing = existing_by_sha[sha]
            reason = "exact_file_sha256_existing"
        elif rgb in existing_by_rgb:
            matched_existing = existing_by_rgb[rgb]
            reason = "exact_rgb_hash_existing"
        else:
            # Pairwise pHash comparison against existing records
            for e in existing_records:
                ep_n = e["phash"]
                ep_m = e["phash_mirror"]
                d = min_phash_distance(p_n, p_m, ep_n, ep_m)
                if d <= threshold:
                    matched_existing = e
                    reason = f"near_phash_existing_dist_{d}"
                    min_dist = d
                    break

        if matched_existing is not None:
            base_reason = reason.split("_dist_")[0]
            held_existing_reasons[base_reason] += 1
            held_entry = dict(cand)
            held_entry.update({
                "held": True,
                "held_phase": "existing_manifest",
                "hold_reason": reason,
                "matched_existing_id": matched_existing["id"],
                "matched_existing_split": matched_existing["split"],
                "matched_hamming_distance": min_dist,
                "project_split": None,
                "accepted": False,
                "status": "NOT_READY_FOR_TRAINING",
                "phash": hex(cand["phash"]),
                "phash_mirror": hex(cand["phash_mirror"]),
            })
            held_records.append(held_entry)
        else:
            remaining_candidates.append(cand)

    # Phase 2: Transitive clustering among remaining candidates
    n_rem = len(remaining_candidates)
    dsu = IndexDisjointSet(n_rem)

    # Exact SHA256 and RGB hash edges
    sha_map = collections.defaultdict(list)
    rgb_map = collections.defaultdict(list)
    for idx, c in enumerate(remaining_candidates):
        sha_map[c["file_sha256"]].append(idx)
        rgb_map[c["rgb_hash"]].append(idx)

    for group in sha_map.values():
        first = group[0]
        for other in group[1:]:
            dsu.union(first, other)

    for group in rgb_map.values():
        first = group[0]
        for other in group[1:]:
            dsu.union(first, other)

    # Near pHash edges (normal & mirror <= threshold)
    rem_pn = [c["phash"] for c in remaining_candidates]
    rem_pm = [c["phash_mirror"] for c in remaining_candidates]

    for i in range(n_rem):
        p1 = rem_pn[i]
        pm1 = rem_pm[i]
        for j in range(i + 1, n_rem):
            p2 = rem_pn[j]
            pm2 = rem_pm[j]
            if is_near_phash(p1, pm1, p2, pm2, threshold=threshold):
                dsu.union(i, j)

    # Component aggregations
    components: Dict[int, List[int]] = collections.defaultdict(list)
    for idx in range(n_rem):
        root = dsu.find(idx)
        components[root].append(idx)

    queue_records: List[Dict[str, Any]] = []
    held_clustering_reasons: Dict[str, int] = collections.defaultdict(int)

    for idx in range(n_rem):
        root = dsu.find(idx)
        cand = remaining_candidates[idx]
        rep = remaining_candidates[root]
        comp_size = len(components[root])
        head_stats = check_small_head_boxes(cand)

        if idx == root:
            # Deterministic first representative of the connected component
            queue_entry = dict(cand)
            queue_entry.update({
                "project_split": None,
                "accepted": False,
                "status": "NOT_READY_FOR_TRAINING",
                "construction_context_review": "PENDING",
                "annotation_review": "PENDING",
                "hard_negative_review": "PENDING",
                "scene_review": "PENDING",
                "scene_independence_asserted": False,
                "cluster_root_id": rep["id"],
                "cluster_size": comp_size,
                "has_small_head": head_stats["has_small_head"],
                "small_head_boxes_count": head_stats["small_boxes_total"],
                "phash": hex(cand["phash"]),
                "phash_mirror": hex(cand["phash_mirror"]),
            })
            queue_records.append(queue_entry)
        else:
            # Held non-representative in candidate cluster
            d = min_phash_distance(cand["phash"], cand["phash_mirror"], rep["phash"], rep["phash_mirror"])
            if cand["file_sha256"] == rep["file_sha256"]:
                reason_str = "exact_file_sha256_candidate_cluster"
            elif cand["rgb_hash"] == rep["rgb_hash"]:
                reason_str = "exact_rgb_hash_candidate_cluster"
            elif d <= threshold:
                reason_str = f"near_phash_candidate_cluster_dist_{d}"
            else:
                reason_str = "transitive_cluster_candidate"

            base_reason = reason_str.split("_dist_")[0]
            held_clustering_reasons[base_reason] += 1

            held_entry = dict(cand)
            held_entry.update({
                "held": True,
                "held_phase": "candidate_cluster",
                "hold_reason": reason_str,
                "representative_id": rep["id"],
                "cluster_root_id": rep["id"],
                "cluster_size": comp_size,
                "matched_hamming_distance": d if d <= threshold else None,
                "project_split": None,
                "accepted": False,
                "status": "NOT_READY_FOR_TRAINING",
                "phash": hex(cand["phash"]),
                "phash_mirror": hex(cand["phash_mirror"]),
            })
            held_records.append(held_entry)

    # Component metrics
    comp_sizes = [len(members) for members in components.values()]
    singleton_count = sum(1 for sz in comp_sizes if sz == 1)
    multi_count = sum(1 for sz in comp_sizes if sz > 1)
    max_size = max(comp_sizes, default=0)
    size_dist: Dict[str, int] = collections.defaultdict(int)
    for sz in comp_sizes:
        size_dist[str(sz)] += 1

    # Source breakdown metrics
    # Use the resolved catalog path as the aggregation key; two directories can
    # legitimately contain a file with the same basename.
    catalog_names = [p["path"] for p in catalogs_evidence]
    source_counts: Dict[str, Dict[str, int]] = {}
    for path_key in catalog_names:
        filename = Path(path_key).name
        tot_c = sum(1 for c in all_candidates if c["source_catalog_path"] == path_key)
        h_ex = sum(1 for h in held_records if h["source_catalog_path"] == path_key and h["held_phase"] == "existing_manifest")
        h_cl = sum(1 for h in held_records if h["source_catalog_path"] == path_key and h["held_phase"] == "candidate_cluster")
        q_rep = sum(1 for q in queue_records if q["source_catalog_path"] == path_key)
        source_counts[path_key] = {
            "total_candidates": tot_c,
            "held_against_existing": h_ex,
            "held_in_candidate_clustering": h_cl,
            "queue_representatives": q_rep,
            "filename": filename,
        }

    # Target box metrics (kept compact without large coordinate arrays)
    tot_hat = sum(q["mapped_class_counts"]["0"] for q in queue_records)
    tot_person = sum(q["mapped_class_counts"]["1"] for q in queue_records)
    img_hat = sum(1 for q in queue_records if q["mapped_class_counts"]["0"] > 0)
    img_person = sum(1 for q in queue_records if q["mapped_class_counts"]["1"] > 0)
    img_both = sum(1 for q in queue_records if q["mapped_class_counts"]["0"] > 0 and q["mapped_class_counts"]["1"] > 0)

    # Small head metrics
    q_small_img = sum(1 for q in queue_records if q["has_small_head"])
    q_small_boxes = sum(q["small_head_boxes_count"] for q in queue_records)
    all_small_img = sum(1 for c in all_candidates if check_small_head_boxes(c)["has_small_head"])

    # Detailed caveats
    caveats = [
        "NOT_READY_FOR_TRAINING: intake tool produces conservative review queue only; images are technical candidates pending visual evaluation.",
        "Never assert complete scene independence: visual pHash near-duplicate clustering mitigates duplication but does not guarantee semantic scene independence.",
        "Technical validation of bounding box dimensions and hashes does not establish ground-truth annotation accuracy.",
        "Visual construction context, headwear distinctions (hard hat vs other headwear), and hard negative status require visual domain expert review.",
        "All gates pending: construction_context_review, annotation_review, hard_negative_review, scene_review.",
        "No project train/val/test splits assigned; project_split is null and accepted is false.",
        "Existing frozen dataset and manifests remain completely unmutated and logically read-only.",
        "Large candidate box counts are summarized at high level to keep summary compact and efficient.",
    ]

    summary: Dict[str, Any] = {
        "status": "NOT_READY_FOR_TRAINING",
        "project_split": None,
        "accepted": False,
        "all_gates_pending": True,
        "review_gates": {
            "construction_context_review": "PENDING",
            "annotation_review": "PENDING",
            "hard_negative_review": "PENDING",
            "scene_review": "PENDING",
        },
        "threshold": threshold,
        "evidence_hashes": {
            "existing_manifest_path": str(existing_manifest_path.resolve()),
            "existing_manifest_sha256": manifest_sha,
            "catalogs": catalogs_evidence,
        },
        "counts": {
            "total_candidates_evaluated": len(all_candidates),
            "existing_images_checked": len(existing_records),
            "total_held": len(held_records),
            "held_against_existing": len([h for h in held_records if h["held_phase"] == "existing_manifest"]),
            "held_in_candidate_clustering": len([h for h in held_records if h["held_phase"] == "candidate_cluster"]),
            "queue_representatives": len(queue_records),
        },
        "source_counts": source_counts,
        "held_reasons": {
            "against_existing": dict(held_existing_reasons),
            "within_candidate_clusters": dict(held_clustering_reasons),
        },
        "representative_counts": {
            "total_representatives": len(queue_records),
            "hat_objects": tot_hat,
            "person_objects": tot_person,
            "total_mapped_boxes": tot_hat + tot_person,
            "images_with_hat": img_hat,
            "images_with_person": img_person,
            "images_with_both": img_both,
        },
        "candidate_components": {
            "total_remaining_evaluated": n_rem,
            "total_components": len(components),
            "singleton_components": singleton_count,
            "multi_item_components": multi_count,
            "max_component_size": max_size,
            "size_distribution": dict(sorted(size_dist.items(), key=lambda x: int(x[0]))),
        },
        "small_head_images": {
            "pixel_area_threshold": SMALL_HEAD_MAX_PIXEL_AREA,
            "queue_images_with_small_heads": q_small_img,
            "queue_small_head_boxes_total": q_small_boxes,
            "all_evaluated_candidates_with_small_heads": all_small_img,
        },
        "contact_sheets": {
            "cell_width": 360,
            "cell_height": 280,
            "grid": "4x4",
            "cells_per_page": 16,
            "directory": "contact-sheets",
            "index_file": "contact-sheet-index.json",
        },
        "caveats": caveats,
    }

    # Physical build into staging directory
    try:
        staging_path.mkdir(parents=True, exist_ok=False)

        # Generate contact sheets and page index
        index_entries, total_pages = generate_contact_sheets(queue_records, staging_path)
        summary["contact_sheets"]["total_pages"] = total_pages

        contact_sheet_index = {
            "total_pages": total_pages,
            "total_items": len(queue_records),
            "cells_per_page": 16,
            "grid": "4x4",
            "cell_width": 360,
            "cell_height": 280,
            "entries": index_entries,
        }

        # Write output JSON files
        (staging_path / "queue.json").write_text(
            json.dumps(queue_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (staging_path / "held.json").write_text(
            json.dumps(held_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (staging_path / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (staging_path / "contact-sheet-index.json").write_text(
            json.dumps(contact_sheet_index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        # Atomic rename: staging -> final destination
        staging_path.rename(final_output)

        return summary
    except Exception:
        if staging_path.exists():
            shutil.rmtree(staging_path, ignore_errors=True)
        raise


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command line arguments for the review queue builder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        dest="catalogs",
        action="append",
        required=True,
        type=Path,
        help="Path to candidate catalog JSON array (repeatable).",
    )
    parser.add_argument(
        "--existing-manifest",
        required=True,
        type=Path,
        help="Path to existing dataset manifest JSON array.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory path (must not exist).",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=8,
        help="pHash Hamming distance threshold (default: 8, valid: 0..16).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    args = parse_args(argv)

    if args.threshold < 0 or args.threshold > 16:
        sys.stderr.write(f"Error: --threshold must be between 0 and 16, got {args.threshold}\n")
        return 1

    try:
        summary = build_review_queue(
            catalog_paths=args.catalogs,
            existing_manifest_path=args.existing_manifest,
            output_path=args.output,
            threshold=args.threshold,
        )
        compact_summary = {
            "status": summary["status"],
            "total_candidates": summary["counts"]["total_candidates_evaluated"],
            "held_existing": summary["counts"]["held_against_existing"],
            "held_clustering": summary["counts"]["held_in_candidate_clustering"],
            "queue_representatives": summary["counts"]["queue_representatives"],
            "mapped_boxes": summary["representative_counts"]["total_mapped_boxes"],
            "small_head_images": summary["small_head_images"]["queue_images_with_small_heads"],
            "contact_sheet_pages": summary["contact_sheets"]["total_pages"],
            "output": str(args.output.resolve()),
        }
        print(json.dumps(compact_summary, separators=(",", ":")))
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
