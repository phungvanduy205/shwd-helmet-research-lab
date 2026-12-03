#!/usr/bin/env python3
"""
scripts/prepare_shel5k_bulk_review.py

Scalable LOCAL visual review packet generator for SHEL5K candidate images.
Prepares candidates for visual review without auto-accepting, importing,
or making accuracy claims.
"""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image


def check_no_symlinks(*paths: Path | str | None) -> None:
    """Verify that none of the provided paths or their ancestors are symlinks."""
    for p in paths:
        if p is None:
            continue
        curr = Path(p)
        if curr.is_symlink():
            raise ValueError(f"Symlink detected in path: {curr}")
        while not curr.exists() and curr != curr.parent:
            curr = curr.parent
            if curr.is_symlink():
                raise ValueError(f"Symlink detected in path: {curr}")
        while curr != curr.parent:
            if curr.is_symlink():
                raise ValueError(f"Symlink detected in path hierarchy: {curr}")
            curr = curr.parent


def check_path_overlap(output_path: Path, input_paths: list[Path | None]) -> None:
    """Ensure output path does not collide with or contain/reside inside any input path."""
    out_res = output_path.resolve()
    for inp in input_paths:
        if inp is None:
            continue
        inp_res = Path(inp).resolve()
        if out_res == inp_res:
            raise ValueError(f"Output path overlaps with input path: {inp_res}")
        if out_res in inp_res.parents:
            raise ValueError(f"Input path is inside output path: {inp_res}")
        if inp_res in out_res.parents and inp_res.is_dir():
            raise ValueError(f"Output path is inside input directory: {inp_res}")


SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def is_safe_id(val: object) -> bool:
    """Validate id is safe ASCII [A-Za-z0-9_-]+ to prevent directory traversal."""
    return isinstance(val, str) and bool(SAFE_ID_PATTERN.fullmatch(val))


def compute_phash_from_bgr(img_bgr: np.ndarray) -> str:
    """
    Compute perceptual hash matching established convention:
    1. Create PIL Image from cv2 BGR converted to RGB
    2. Grayscale via PIL .convert('L')
    3. resize((32, 32), Image.Resampling.LANCZOS)
    4. float32 numpy array
    5. cv2.dct(array)[:8, :8].flatten()[1:] (63 coefficients excluding DC)
    6. coeff > np.median(coeff)
    7. np.packbits(...).tobytes()
    8. int.from_bytes(..., 'big')
    9. return hex(value)
    """
    if img_bgr.ndim == 3:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    pil_img = Image.fromarray(img_rgb)
    gray = pil_img.convert("L")
    resized = gray.resize((32, 32), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32)
    dct = cv2.dct(arr)
    coeff = dct[:8, :8].flatten()[1:]
    diff = coeff > np.median(coeff)
    val = int.from_bytes(np.packbits(diff).tobytes(), "big")
    return hex(val)


def compute_phash_mirror_from_bgr(img_bgr: np.ndarray) -> str:
    """Compute perceptual hash of horizontally flipped image."""
    flipped = cv2.flip(img_bgr, 1)
    return compute_phash_from_bgr(flipped)


@functools.lru_cache(maxsize=131072)
def parse_hash_int(h: str | int) -> int:
    """Parse hex string (with or without 0x prefix) to int with LRU cache."""
    if isinstance(h, int):
        return h
    return int(str(h), 16)


def hamming_distance(h1: str | int, h2: str | int) -> int:
    """Calculate hamming distance using popcount on XOR."""
    return (parse_hash_int(h1) ^ parse_hash_int(h2)).bit_count()


def min_mirror_distance(
    h1: str | int,
    h1_m: str | int,
    h2: str | int,
    h2_m: str | int | None = None,
) -> int:
    """Minimum hamming distance between candidate and reference (with mirror support)."""
    i1 = parse_hash_int(h1)
    i1_m = parse_hash_int(h1_m)
    i2 = parse_hash_int(h2)
    d1 = (i1 ^ i2).bit_count()
    d2 = (i1_m ^ i2).bit_count()
    if h2_m is not None:
        i2_m = parse_hash_int(h2_m)
        d3 = (i1 ^ i2_m).bit_count()
        d4 = (i1_m ^ i2_m).bit_count()
        return min(d1, d2, d3, d4)
    return min(d1, d2)


def compute_rgb_hash_from_bgr(img_bgr: np.ndarray) -> str:
    """Compute SHA-256 hash of RGB pixel bytes prefixed with '{width}x{height}:'."""
    h, w = img_bgr.shape[:2]
    if img_bgr.ndim == 3:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    prefix = f"{w}x{h}:".encode("ascii")
    return hashlib.sha256(prefix + rgb.tobytes()).hexdigest()


def validate_box(
    box: dict,
    width: int,
    height: int,
    min_box_side: float = 12.0,
) -> tuple[bool, str | None]:
    """
    Validate mapped box:
    - Numeric coordinates finite and not bool
    - class_id in (0, 1), not bool
    - min box side >= min_box_side
    - coordinates strictly within 0..width and 0..height
    - normalized box corners strictly within 0..1
    - normalized bbox agrees with source_xyxy within 1e-6
    """
    if (
        isinstance(min_box_side, bool)
        or not isinstance(min_box_side, (int, float))
        or not math.isfinite(min_box_side)
        or min_box_side <= 0
    ):
        raise ValueError(f"Invalid min_box_side: {min_box_side}")

    min_box_side = float(min_box_side)

    if not isinstance(box, dict):
        return False, "box_not_dict"

    cid = box.get("class_id")
    if isinstance(cid, bool) or not isinstance(cid, int) or cid not in (0, 1):
        return False, "invalid_class_id"

    # source_xyxy validation
    xyxy = box.get("source_xyxy")
    if not isinstance(xyxy, (list, tuple)) or len(xyxy) != 4:
        return False, "invalid_source_xyxy"
    for v in xyxy:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False, "non_finite_xyxy"
    x1, y1, x2, y2 = xyxy
    if x1 >= x2 or y1 >= y2:
        return False, "inverted_coords"
    if x1 < 0.0 or y1 < 0.0 or x2 > float(width) or y2 > float(height):
        return False, "box_out_of_bounds"
    bw = x2 - x1
    bh = y2 - y1
    if bw < min_box_side or bh < min_box_side:
        return False, "box_side_too_small"

    # bbox validation
    bbox = box.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False, "invalid_bbox"
    for v in bbox:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False, "non_finite_bbox"
    xc, yc, nw, nh = bbox
    if nw <= 0.0 or nh <= 0.0:
        return False, "non_positive_bbox_dimensions"

    # normalized box corners within 0..1
    x_min = xc - nw / 2.0
    y_min = yc - nh / 2.0
    x_max = xc + nw / 2.0
    y_max = yc + nh / 2.0
    if x_min < -1e-6 or y_min < -1e-6 or x_max > 1.0 + 1e-6 or y_max > 1.0 + 1e-6:
        return False, "bbox_corners_out_of_bounds"

    # normalized bbox agrees with source_xyxy within 1e-6
    expected_xc = (x1 + x2) / (2.0 * width)
    expected_yc = (y1 + y2) / (2.0 * height)
    expected_nw = bw / float(width)
    expected_nh = bh / float(height)

    if (
        abs(xc - expected_xc) > 1e-6
        or abs(yc - expected_yc) > 1e-6
        or abs(nw - expected_nw) > 1e-6
        or abs(nh - expected_nh) > 1e-6
    ):
        return False, "bbox_inconsistent"

    return True, None


def validate_candidate_row(
    row: dict,
    min_box_side: float = 12.0,
    max_heads: int = 8,
) -> tuple[bool, str | None]:
    """Validate top-level row fields, safe ASCII ID, issues list, and mapped_boxes."""
    if (
        isinstance(min_box_side, bool)
        or not isinstance(min_box_side, (int, float))
        or not math.isfinite(min_box_side)
        or min_box_side <= 0
    ):
        raise ValueError(f"Invalid min_box_side: {min_box_side}")

    if (
        isinstance(max_heads, bool)
        or not isinstance(max_heads, int)
        or max_heads <= 0
    ):
        raise ValueError(f"Invalid max_heads: {max_heads}")

    min_box_side = float(min_box_side)

    if not isinstance(row, dict):
        return False, "row_not_dict"
    if "id" not in row or "archive_image_member" not in row or "archive_annotation_member" not in row:
        return False, "missing_required_fields"

    row_id = row.get("id")
    if not is_safe_id(row_id):
        return False, "invalid_id"

    w = row.get("width")
    h = row.get("height")
    if isinstance(w, bool) or isinstance(h, bool) or type(w) is not int or type(h) is not int or w <= 0 or h <= 0:
        return False, "invalid_dimensions"

    issues = row.get("issues")
    if issues and len(issues) > 0:
        return False, "row_has_issues"

    boxes = row.get("mapped_boxes")
    if not isinstance(boxes, list):
        return False, "mapped_boxes_not_list"
    if len(boxes) < 1 or len(boxes) > max_heads:
        return False, "head_count_out_of_range"

    for box in boxes:
        ok, reason = validate_box(box, w, h, min_box_side=min_box_side)
        if not ok:
            return False, reason

    return True, None


def normalize_path_list(
    paths: str | Path | list[str | Path] | tuple[str | Path, ...] | None,
) -> list[Path]:
    """Normalize input into a list of Path objects, filtering out None or empty paths."""
    if paths is None:
        return []
    if isinstance(paths, (str, Path)):
        s = str(paths).strip()
        return [Path(paths)] if s else []
    res: list[Path] = []
    for p in paths:
        if p is not None:
            s = str(p).strip()
            if s:
                res.append(Path(p))
    return res


def load_excluded_ids(
    excluded_input: str | Path | list[str | Path] | tuple[str | Path, ...] | None,
) -> set[str]:
    """Load set of excluded IDs from either a list or object dictionary across all excluded files."""
    paths = normalize_path_list(excluded_input)
    if not paths:
        return set()

    excluded: set[str] = set()

    def add_id(val: str) -> None:
        s = str(val).strip()
        if not s:
            return
        excluded.add(s)
        if s.startswith("shel5k_v4_"):
            excluded.add(s[len("shel5k_v4_") :])
        else:
            excluded.add(f"shel5k_v4_{s}")

    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    eid = item.get("id") or item.get("source_id")
                    if eid is not None:
                        add_id(str(eid))
                elif isinstance(item, str):
                    add_id(item)
        elif isinstance(data, dict):
            records = (
                data.get("records")
                or data.get("rows")
                or data.get("items")
                or data.get("images")
                or data.get("candidates")
            )
            if isinstance(records, list):
                for item in records:
                    if isinstance(item, dict):
                        eid = item.get("id") or item.get("source_id")
                        if eid is not None:
                            add_id(str(eid))
            else:
                for k, v in data.items():
                    add_id(str(k))
                    if isinstance(v, dict):
                        vid = v.get("id") or v.get("source_id")
                        if vid is not None:
                            add_id(str(vid))
    return excluded


def load_base_manifest(
    base_path: Path,
) -> tuple[set[str], set[str], set[str], set[str], list[dict]]:
    """
    Load base manifest items and extract:
    - base_ids
    - imported_source_ids
    - base_sha256s
    - base_rgb_hashes
    - base_records for pHash distance comparisons
    """
    with open(base_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if "manifest" in data:
            items = data["manifest"]
        elif "rows" in data:
            items = data["rows"]
        elif "items" in data:
            items = data["items"]
        else:
            items = list(data.values())
    else:
        items = data

    base_ids: set[str] = set()
    imported_source_ids: set[str] = set()
    base_sha256s: set[str] = set()
    base_rgb_hashes: set[str] = set()
    base_records: list[dict] = []

    for item in items:
        bid = str(item.get("id", "")).strip()
        if not bid:
            continue
        base_ids.add(bid)
        if bid.startswith("shel5k_v4_"):
            imported_source_ids.add(bid[len("shel5k_v4_") :])
        else:
            imported_source_ids.add(bid)
            base_ids.add(f"shel5k_v4_{bid}")

        sha = item.get("sha256")
        if sha:
            base_sha256s.add(str(sha).lower().strip())

        rgb_h = item.get("rgb_hash") or item.get("rgb_sha256")
        if rgb_h:
            base_rgb_hashes.add(str(rgb_h).lower().strip())

        ph = str(item.get("phash", "")).strip()
        ph_m = str(item.get("phash_mirror", "")).strip() or ph
        if ph:
            base_records.append({
                "id": bid,
                "phash": ph,
                "phash_mirror": ph_m,
                "phash_int": parse_hash_int(ph),
                "phash_mirror_int": parse_hash_int(ph_m),
            })

    return base_ids, imported_source_ids, base_sha256s, base_rgb_hashes, base_records


def rank_candidates(candidates: list[dict], seed: int) -> list[dict]:
    """
    Deterministically rank candidates:
    - 1 mixed : 2 helmet global mix
    - Random shuffle across head-count categories (not exhausting all 8-head scenes before any 1/2 head)
    - Bare-only fallback placed last
    - Deterministic random shuffle based on seed
    """
    rng = random.Random(seed)

    mixed_pool: list[dict] = []
    helmet_pool: list[dict] = []
    bare_pool: list[dict] = []

    for cand in sorted(candidates, key=lambda c: str(c.get("id", ""))):
        classes = {b["class_id"] for b in cand.get("mapped_boxes", [])}
        if 0 in classes and 1 in classes:
            mixed_pool.append(cand)
        elif classes == {0}:
            helmet_pool.append(cand)
        else:
            bare_pool.append(cand)

    rng.shuffle(mixed_pool)
    rng.shuffle(helmet_pool)
    rng.shuffle(bare_pool)

    ranked: list[dict] = []
    m_idx = 0
    h_idx = 0
    while m_idx < len(mixed_pool) or h_idx < len(helmet_pool):
        if m_idx < len(mixed_pool):
            ranked.append(mixed_pool[m_idx])
            m_idx += 1
        for _ in range(2):
            if h_idx < len(helmet_pool):
                ranked.append(helmet_pool[h_idx])
                h_idx += 1
        if m_idx >= len(mixed_pool) and h_idx < len(helmet_pool):
            ranked.extend(helmet_pool[h_idx:])
            break
        if h_idx >= len(helmet_pool) and m_idx < len(mixed_pool):
            ranked.extend(mixed_pool[m_idx:])
            break

    ranked.extend(bare_pool)
    return ranked


def generate_sheets(selected: list[dict], output_path: Path) -> None:
    """
    Save original sheets and overlay sheets separately in pages of 16 candidates:
    - 4 columns x 4 rows
    - Cell size: 416 width x 442 height (title row 26, full original image fitted 416x416)
    - Total sheet dimensions: 1664 x 1768
    - originals-001.jpg / labels-001.jpg
    - Original must have no drawn labels
    - Overlay green=0, red=1, thin 1px boxes and small numbers with no filled patches
    """
    total = len(selected)
    if total == 0:
        return

    num_pages = (total + 15) // 16
    for page_idx in range(num_pages):
        page_num = page_idx + 1
        page_items = selected[page_idx * 16 : (page_idx + 1) * 16]

        orig_sheet = np.full((1768, 1664, 3), 220, dtype=np.uint8)
        label_sheet = np.full((1768, 1664, 3), 220, dtype=np.uint8)

        for cell_idx in range(16):
            r = cell_idx // 4
            c = cell_idx % 4
            x = c * 416
            y = r * 442

            title_y_start = y
            title_y_end = y + 26
            img_y_start = y + 26
            img_y_end = y + 442

            if cell_idx < len(page_items):
                cand = page_items[cell_idx]
                review_idx = cand.get("review_index", page_idx * 16 + cell_idx)
                cand_id = str(cand["id"])
                boxes = cand.get("mapped_boxes", [])
                c0_cnt = sum(1 for b in boxes if b["class_id"] == 0)
                c1_cnt = sum(1 for b in boxes if b["class_id"] == 1)

                title_text = f"#{review_idx} {cand_id} (h={len(boxes)}, c0={c0_cnt}, c1={c1_cnt})"

                for canvas in (orig_sheet, label_sheet):
                    canvas[title_y_start:title_y_end, x : x + 416] = (40, 40, 40)
                    cv2.putText(
                        canvas,
                        title_text,
                        (x + 6, y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (240, 240, 240),
                        1,
                        cv2.LINE_AA,
                    )

                img_bgr = cand["_bgr_img"]
                h_orig, w_orig = img_bgr.shape[:2]
                if (w_orig, h_orig) != (416, 416):
                    img_fitted = cv2.resize(img_bgr, (416, 416), interpolation=cv2.INTER_AREA)
                else:
                    img_fitted = img_bgr.copy()

                # Original sheet has no drawn labels
                orig_sheet[img_y_start:img_y_end, x : x + 416] = img_fitted

                # Overlay sheet: green=0, red=1, thin 1px box, small numbers, no filled patches
                overlay_img = img_fitted.copy()
                scale_x = 416.0 / w_orig
                scale_y = 416.0 / h_orig

                for b in boxes:
                    cid = b["class_id"]
                    color = (0, 255, 0) if cid == 0 else (0, 0, 255)
                    x1, y1, x2, y2 = b["source_xyxy"]
                    bx1 = max(0, min(415, int(round(x1 * scale_x))))
                    by1 = max(0, min(415, int(round(y1 * scale_y))))
                    bx2 = max(0, min(415, int(round(x2 * scale_x))))
                    by2 = max(0, min(415, int(round(y2 * scale_y))))

                    cv2.rectangle(overlay_img, (bx1, by1), (bx2, by2), color, 1)

                    tx = bx1 + 2
                    ty = by1 - 2 if by1 >= 12 else by1 + 10
                    cv2.putText(
                        overlay_img,
                        str(cid),
                        (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        color,
                        1,
                        cv2.LINE_AA,
                    )

                label_sheet[img_y_start:img_y_end, x : x + 416] = overlay_img

            else:
                orig_sheet[title_y_start:title_y_end, x : x + 416] = (80, 80, 80)
                label_sheet[title_y_start:title_y_end, x : x + 416] = (80, 80, 80)
                cv2.putText(
                    orig_sheet,
                    "[EMPTY]",
                    (x + 6, y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    label_sheet,
                    "[EMPTY]",
                    (x + 6, y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )
                orig_sheet[img_y_start:img_y_end, x : x + 416] = (180, 180, 180)
                label_sheet[img_y_start:img_y_end, x : x + 416] = (180, 180, 180)

        orig_filename = output_path / f"originals-{page_num:03d}.jpg"
        label_filename = output_path / f"labels-{page_num:03d}.jpg"

        orig_rgb = cv2.cvtColor(orig_sheet, cv2.COLOR_BGR2RGB)
        Image.fromarray(orig_rgb).save(orig_filename, format="JPEG", quality=95)
        if not orig_filename.is_file() or orig_filename.stat().st_size == 0:
            raise RuntimeError(f"Failed to write JPEG sheet to {orig_filename}")

        label_rgb = cv2.cvtColor(label_sheet, cv2.COLOR_BGR2RGB)
        Image.fromarray(label_rgb).save(label_filename, format="JPEG", quality=95)
        if not label_filename.is_file() or label_filename.stat().st_size == 0:
            raise RuntimeError(f"Failed to write JPEG sheet to {label_filename}")


def prepare(
    index: str | Path,
    archive: str | Path,
    base_manifest: str | Path,
    excluded_review: str | Path | list[str | Path] | tuple[str | Path, ...] | None = None,
    output: str | Path | None = None,
    limit: int = 640,
    seed: int = 20261031,
    archive_sha: str | None = None,
    min_box_side: float = 12.0,
    max_heads: int = 8,
) -> dict:
    """
    Prepare visual review packet for SHEL5K candidates.
    - Validates paths before mutation
    - Rejects preexisting output, symlinks, path overlaps
    - Verifies archive integrity and optional archive_sha
    - Filters base imported, excluded IDs, geometry issues, <=8bit near duplicates
    - Ranks deterministically prioritizing higher head counts up to max_heads and aiming 1/3 mixed
    - Generates original and overlay sheets, images/, labels/, and pending-review.json
    - Returns packet summary dictionary
    """
    if (
        isinstance(min_box_side, bool)
        or not isinstance(min_box_side, (int, float))
        or not math.isfinite(min_box_side)
        or min_box_side <= 0
    ):
        raise ValueError(f"Invalid min_box_side: {min_box_side}")

    if (
        isinstance(max_heads, bool)
        or not isinstance(max_heads, int)
        or max_heads <= 0
    ):
        raise ValueError(f"Invalid max_heads: {max_heads}")

    min_box_side = float(min_box_side)

    if output is None:
        raise ValueError("Output path is required")

    index_path = Path(index)
    archive_path = Path(archive)
    base_path = Path(base_manifest)
    excluded_paths = normalize_path_list(excluded_review)
    output_path = Path(output)

    # 1. Reject symlinks in paths or existing ancestors
    check_no_symlinks(index_path, archive_path, base_path, *excluded_paths, output_path)

    # 2. Reject path overlaps before generic output existence rejection
    check_path_overlap(output_path, [index_path, archive_path, base_path, *excluded_paths])

    # 3. Output must NOT exist (retain FileExistsError for unrelated existing outputs)
    if output_path.exists():
        raise FileExistsError(f"Output directory already exists: {output_path}")

    # 4. Inputs must exist
    if not index_path.is_file():
        raise FileNotFoundError(f"Source index not found: {index_path}")
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")
    if not base_path.is_file():
        raise FileNotFoundError(f"Base manifest not found: {base_path}")
    for ep in excluded_paths:
        if not ep.is_file():
            raise FileNotFoundError(f"Excluded review not found: {ep}")

    # 5. Validate archive SHA-256 if provided BEFORE processing
    if archive_sha:
        hasher = hashlib.sha256()
        with open(archive_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        actual_sha = hasher.hexdigest()
        if actual_sha.lower() != archive_sha.lower().strip():
            raise ValueError(
                f"Archive SHA-256 mismatch: expected {archive_sha}, got {actual_sha}"
            )

    # 6. Validate zip archive can be read
    try:
        with zipfile.ZipFile(archive_path, "r") as zf_test:
            corrupt_member = zf_test.testzip()
            if corrupt_member is not None:
                raise ValueError(f"Corrupt member in archive: {corrupt_member}")
    except Exception as e:
        raise ValueError(f"Cannot open or verify zip archive: {e}") from e

    # 7. Load inputs
    with open(index_path, "r", encoding="utf-8") as f:
        index_data = json.load(f)
    if isinstance(index_data, dict):
        source_rows = index_data.get("rows") or index_data.get("items") or index_data.get("images") or []
    else:
        source_rows = index_data

    # Reject duplicate source IDs in index before writes
    seen_source_ids: set[str] = set()
    for row in source_rows:
        if isinstance(row, dict) and "id" in row:
            rid = str(row["id"])
            if rid in seen_source_ids:
                raise ValueError(f"Duplicate source ID in index: {rid}")
            seen_source_ids.add(rid)

    excluded_ids = load_excluded_ids(excluded_paths)
    base_ids, imported_source_ids, base_sha256s, base_rgb_hashes, base_records = load_base_manifest(base_path)

    filter_counts: dict[str, int] = {
        "excluded_source_ids": 0,
        "imported_base_ids": 0,
        "malformed_record": 0,
        "geometry_or_box_issues": 0,
        "head_count_out_of_range": 0,
        "box_side_too_small": 0,
        "missing_archive_members": 0,
        "dimension_mismatch": 0,
        "corrupt_image": 0,
        "exact_image_duplicates_base": 0,
        "exact_rgb_duplicates_base": 0,
        "base_near_duplicates": 0,
        "exact_duplicates_selected": 0,
        "perceptual_duplicates_selected": 0,
    }

    eligible_candidates: list[dict] = []

    # 8. Filter and validate candidates
    with zipfile.ZipFile(archive_path, "r") as zf:
        archive_members = set(zf.namelist())

        for row in source_rows:
            if not isinstance(row, dict):
                filter_counts["malformed_record"] += 1
                continue

            row_id = str(row.get("id", "")).strip()
            if not row_id:
                filter_counts["malformed_record"] += 1
                continue

            # Excluded IDs
            if row_id in excluded_ids or f"shel5k_v4_{row_id}" in excluded_ids:
                filter_counts["excluded_source_ids"] += 1
                continue

            # Imported base IDs
            if (
                row_id in imported_source_ids
                or row_id in base_ids
                or f"shel5k_v4_{row_id}" in base_ids
            ):
                filter_counts["imported_base_ids"] += 1
                continue

            # Validate geometry and boxes
            valid, reason = validate_candidate_row(
                row,
                min_box_side=min_box_side,
                max_heads=max_heads,
            )
            if not valid:
                if reason == "head_count_out_of_range":
                    filter_counts["head_count_out_of_range"] += 1
                elif reason == "box_side_too_small":
                    filter_counts["box_side_too_small"] += 1
                elif reason in ("missing_required_fields", "row_not_dict", "invalid_id"):
                    filter_counts["malformed_record"] += 1
                else:
                    filter_counts["geometry_or_box_issues"] += 1
                continue

            img_member = row.get("archive_image_member", "")
            ann_member = row.get("archive_annotation_member", "")
            if img_member not in archive_members or ann_member not in archive_members:
                filter_counts["missing_archive_members"] += 1
                continue

            # Read image and annotation bytes
            try:
                raw_img_bytes = zf.read(img_member)
                raw_ann_bytes = zf.read(ann_member)
            except Exception:
                filter_counts["missing_archive_members"] += 1
                continue

            # Decode image and check dimensions
            nparr = np.frombuffer(raw_img_bytes, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                filter_counts["corrupt_image"] += 1
                continue

            h_act, w_act = img_bgr.shape[:2]
            if w_act != row["width"] or h_act != row["height"]:
                filter_counts["dimension_mismatch"] += 1
                continue

            img_sha256 = hashlib.sha256(raw_img_bytes).hexdigest()
            ann_sha256 = hashlib.sha256(raw_ann_bytes).hexdigest()

            # Verify original annotation hash and image hash if specified in source index
            expected_img_sha = row.get("image_sha256") or row.get("archive_image_sha256")
            if expected_img_sha and str(expected_img_sha).lower().strip() != img_sha256.lower():
                filter_counts["image_hash_mismatch"] = filter_counts.get("image_hash_mismatch", 0) + 1
                continue

            expected_ann_sha = row.get("source_annotation_sha256") or row.get("archive_annotation_sha256")
            if expected_ann_sha and str(expected_ann_sha).lower().strip() != ann_sha256.lower():
                filter_counts["annotation_hash_mismatch"] = filter_counts.get("annotation_hash_mismatch", 0) + 1
                continue

            rgb_hash = compute_rgb_hash_from_bgr(img_bgr)

            # Check exact duplicates against base
            if img_sha256.lower() in base_sha256s:
                filter_counts["exact_image_duplicates_base"] += 1
                continue
            if rgb_hash.lower() in base_rgb_hashes:
                filter_counts["exact_rgb_duplicates_base"] += 1
                continue

            # Check perceptual hash against base
            phash = compute_phash_from_bgr(img_bgr)
            phash_mirror = compute_phash_mirror_from_bgr(img_bgr)
            phash_int = parse_hash_int(phash)
            phash_mirror_int = parse_hash_int(phash_mirror)

            # Also check if nearest_frozen_phash distance in row is <= 8
            frozen = row.get("nearest_frozen_phash")
            if isinstance(frozen, dict) and "distance" in frozen:
                f_dist = frozen.get("distance")
                if isinstance(f_dist, (int, float)) and f_dist <= 8:
                    filter_counts["base_near_duplicates"] += 1
                    continue

            # Compare against all base records
            base_near = False
            for b in base_records:
                dist = min_mirror_distance(
                    phash_int,
                    phash_mirror_int,
                    b["phash_int"],
                    b["phash_mirror_int"],
                )
                if dist <= 8:
                    base_near = True
                    break
            if base_near:
                filter_counts["base_near_duplicates"] += 1
                continue

            cand_entry = dict(row)
            cand_entry["image_sha256"] = img_sha256
            cand_entry["source_annotation_sha256"] = ann_sha256
            cand_entry["rgb_hash"] = rgb_hash
            cand_entry["phash"] = phash
            cand_entry["phash_mirror"] = phash_mirror
            cand_entry["_phash_int"] = phash_int
            cand_entry["_phash_mirror_int"] = phash_mirror_int
            cand_entry["_raw_image_bytes"] = raw_img_bytes
            cand_entry["_bgr_img"] = img_bgr

            eligible_candidates.append(cand_entry)

    # 9. Deterministic ranking
    ranked_candidates = rank_candidates(eligible_candidates, seed)

    # 10. Selection with dynamic perceptual deduplication
    selected: list[dict] = []
    for cand in ranked_candidates:
        if len(selected) >= limit:
            break

        is_dup = False
        for s in selected:
            if (
                cand["image_sha256"] == s["image_sha256"]
                or cand["rgb_hash"] == s["rgb_hash"]
            ):
                filter_counts["exact_duplicates_selected"] += 1
                is_dup = True
                break

            dist = min_mirror_distance(
                cand["_phash_int"],
                cand["_phash_mirror_int"],
                s["_phash_int"],
                s["_phash_mirror_int"],
            )
            if dist <= 8:
                filter_counts["perceptual_duplicates_selected"] += 1
                is_dup = True
                break

        if not is_dup:
            selected.append(cand)

    # 11. Compute top 3 nearest base pHashes and nearest selected pHash
    for idx, cand in enumerate(selected):
        cand["review_index"] = idx

        # Nearest base pHashes (top 3)
        b_dists = []
        for b in base_records:
            d = min_mirror_distance(
                cand["_phash_int"],
                cand["_phash_mirror_int"],
                b["phash_int"],
                b["phash_mirror_int"],
            )
            b_dists.append({"id": b["id"], "distance": int(d)})
        b_dists.sort(key=lambda x: x["distance"])
        cand["nearest_base_phash"] = b_dists[:3]

        # Nearest selected pHash
        s_dists = []
        for s_idx, s in enumerate(selected):
            if s_idx == idx:
                continue
            d = min_mirror_distance(
                cand["_phash_int"],
                cand["_phash_mirror_int"],
                s["_phash_int"],
                s["_phash_mirror_int"],
            )
            s_dists.append({"id": s["id"], "distance": int(d)})
        if s_dists:
            s_dists.sort(key=lambda x: x["distance"])
            cand["nearest_selected_phash"] = s_dists[0]
        else:
            cand["nearest_selected_phash"] = None

        cand["status"] = "PENDING_VISUAL_REVIEW"
        cand["accepted"] = False
        # Guarantee no auto-accept or premature validation
        cand["annotation_review_passed"] = False
        cand["visual_review_passed"] = False
        cand["construction_scene"] = False

    # 12. Create output directory and write files
    output_path.mkdir(parents=True, exist_ok=False)
    images_dir = output_path / "images"
    labels_dir = output_path / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Save images and labels
    for cand in selected:
        cid = cand["id"]
        img_dest = images_dir / f"{cid}.png"
        img_dest.write_bytes(cand["_raw_image_bytes"])

        # YOLO label format unchanged from mapped boxes
        label_lines = []
        for b in cand["mapped_boxes"]:
            c_id = b["class_id"]
            bx = b["bbox"]
            label_lines.append(f"{c_id} {bx[0]} {bx[1]} {bx[2]} {bx[3]}")
        label_text = "\n".join(label_lines) + ("\n" if label_lines else "")
        lbl_dest = labels_dir / f"{cid}.txt"
        lbl_dest.write_bytes(label_text.encode("utf-8"))
        cand["label_sha256"] = hashlib.sha256(lbl_dest.read_bytes()).hexdigest()

    # Save visual review sheets
    generate_sheets(selected, output_path)

    # Clean internal temporary keys before saving pending-review.json
    clean_pending_list = []
    for cand in selected:
        clean_row = {k: v for k, v in cand.items() if not k.startswith("_")}
        clean_pending_list.append(clean_row)

    pending_file = output_path / "pending-review.json"
    with open(pending_file, "w", encoding="utf-8") as f:
        json.dump(clean_pending_list, f, indent=2)

    # Calculate statistics for summary
    total_filtered = sum(filter_counts.values())
    mixed_scenes = sum(
        1
        for c in selected
        if {b["class_id"] for b in c["mapped_boxes"]} == {0, 1}
    )
    helmet_only_scenes = sum(
        1
        for c in selected
        if {b["class_id"] for b in c["mapped_boxes"]} == {0}
    )
    head_only_scenes = sum(
        1
        for c in selected
        if {b["class_id"] for b in c["mapped_boxes"]} == {1}
    )
    total_class_0 = sum(
        sum(1 for b in c["mapped_boxes"] if b["class_id"] == 0) for c in selected
    )
    total_class_1 = sum(
        sum(1 for b in c["mapped_boxes"] if b["class_id"] == 1) for c in selected
    )

    head_count_dist: dict[str, int] = collections.defaultdict(int)
    for c in selected:
        cnt_key = str(len(c["mapped_boxes"]))
        head_count_dist[cnt_key] += 1

    summary = {
        "total_source_candidates": len(source_rows),
        "selected_count": len(selected),
        "total_filtered": total_filtered,
        "filter_counts": filter_counts,
        "rejected_filter_counts": filter_counts,
        "min_box_side": min_box_side,
        "max_heads": max_heads,
        "not_semantically_reviewed": True,
        "selection_counts": {
            "total_selected": len(selected),
            "mixed_scenes": mixed_scenes,
            "helmet_only_scenes": helmet_only_scenes,
            "head_only_scenes": head_only_scenes,
            "total_class_0_boxes": total_class_0,
            "total_class_1_boxes": total_class_1,
            "head_count_distribution": dict(sorted(head_count_dist.items(), key=lambda kv: int(kv[0]))),
        },
        "limitations": {
            "source_resolution": "source416px",
            "source416px": True,
            "reviewed_by_human": False,
            "accuracy_claims": "none",
            "no_import_claims": True,
            "candidate_preparation_only": True,
            "not_semantically_reviewed": True,
            "min_box_side": min_box_side,
            "max_heads": max_heads,
        },
        "reviewed_by_human": False,
        "annotation_review_passed": False,
        "visual_review_passed": False,
        "construction_scene": False,
        "seed": seed,
        "limit": limit,
    }
    if archive_sha:
        summary["archive_sha"] = archive_sha

    summary_file = output_path / "packet-summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scalable local visual review packet generator for SHEL5K candidate images."
    )
    parser.add_argument(
        "--index", required=True, type=Path, help="Path to source-index.json"
    )
    parser.add_argument(
        "--archive", required=True, type=Path, help="Path to source archive.zip"
    )
    parser.add_argument(
        "--base-manifest",
        required=True,
        type=Path,
        help="Path to base manifest.json",
    )
    parser.add_argument(
        "--excluded-review",
        dest="excluded_review",
        action="append",
        default=None,
        type=Path,
        help="Path to previous/pending-review.json (repeatable to exclude multiple reviews)",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to new output directory (must not exist)",
    )
    parser.add_argument(
        "--limit",
        default=640,
        type=int,
        help="Maximum candidates to select (default: 640)",
    )
    parser.add_argument(
        "--seed",
        default=20261031,
        type=int,
        help="Deterministic random seed (default: 20261031)",
    )
    parser.add_argument(
        "--archive-sha",
        default=None,
        type=str,
        help="Pinned SHA-256 hex string of the archive zip",
    )
    parser.add_argument(
        "--min-box-side",
        default=12.0,
        type=float,
        help="Minimum bounding box side length in pixels (default: 12.0)",
    )
    parser.add_argument(
        "--max-heads",
        default=8,
        type=int,
        help="Maximum heads per candidate image (default: 8)",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    summary = prepare(
        index=args.index,
        archive=args.archive,
        base_manifest=args.base_manifest,
        excluded_review=args.excluded_review,
        output=args.output,
        limit=args.limit,
        seed=args.seed,
        archive_sha=args.archive_sha,
        min_box_side=args.min_box_side,
        max_heads=args.max_heads,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
