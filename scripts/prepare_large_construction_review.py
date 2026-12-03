#!/usr/bin/env python3
"""
scripts/prepare_large_construction_review.py

Scalable local visual review packet builder for construction dataset candidates.
Prepares candidates for visual review selecting up to 600 distinct useful construction
candidates from already downloaded data.

Selection is NOT semantic acceptance, import, or evidence of model improvement.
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
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np
from PIL import Image


SAFE_ID_REGEX = re.compile(r"^[A-Za-z0-9_-]+$")
HEX_64_REGEX = re.compile(r"^[0-9a-fA-F]{64}$")


def is_symlink_or_junction(p: Path) -> bool:
    """Check if p is a symlink or junction without following target."""
    try:
        if p.is_symlink():
            return True
        is_junc = getattr(p, "is_junction", None)
        if callable(is_junc) and is_junc():
            return True
        os_is_junc = getattr(os.path, "isjunction", None)
        if callable(os_is_junc) and os_is_junc(str(p)):
            return True
    except (OSError, PermissionError, ValueError):
        pass
    return False


def check_no_symlinks(*paths: Path | str | None) -> None:
    """Ensure paths and none of their intermediate ancestors are symlinks or junctions."""
    for p in paths:
        if p is None:
            continue
        curr: Path = Path(p)
        try:
            curr = curr if curr.is_absolute() else curr.absolute()
        except Exception:
            pass
        visited: Set[Path] = set()
        while curr is not None and curr not in visited:
            visited.add(curr)
            if is_symlink_or_junction(curr):
                raise ValueError(f"Symlink or junction disallowed in path: '{curr}'")
            parent = curr.parent
            if parent == curr:
                break
            curr = parent


def check_path_collision(output_path: Path, input_paths: list[Path | None]) -> None:
    """Ensure output path does not collide with, contain, or reside inside any input path."""
    out_res = output_path.resolve()
    for inp in input_paths:
        if inp is None:
            continue
        inp_res = Path(inp).resolve()
        if out_res == inp_res:
            raise ValueError(f"Output path overlaps with input path: '{inp_res}'")
        if out_res in inp_res.parents:
            raise ValueError(f"Input path is inside output path: '{inp_res}'")
        if inp_res in out_res.parents and inp_res.is_dir():
            raise ValueError(f"Output path is inside input directory: '{inp_res}'")


def is_safe_id(val: object) -> bool:
    """Validate id is safe ASCII [A-Za-z0-9_-]+ to prevent directory traversal."""
    return isinstance(val, str) and bool(SAFE_ID_REGEX.fullmatch(val))


def validate_sha256_hex(val: Any) -> Optional[str]:
    """Validate 64-char hex string, returning lowercased value or None."""
    if isinstance(val, str) and HEX_64_REGEX.fullmatch(val.strip()):
        return val.strip().lower()
    return None


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file in streaming chunks."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def source_filename_group(value: str) -> str:
    """Recognize Roboflow re-encodings without treating arbitrary suffixes as aliases."""
    filename = value.replace("\\", "/").rsplit("/", 1)[-1].strip().casefold()
    return filename.split(".rf.", 1)[0] if ".rf." in filename else Path(filename).stem


def compute_phash_from_bgr(img_bgr: np.ndarray) -> str:
    """
    Perceptual hash matching established convention:
    PIL gray -> resize 32x32 LANCZOS -> float32 -> cv2.dct[:8,:8].flatten()[1:] -> >median -> packbits -> hex.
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
    s = str(h).strip()
    return int(s, 16)


def hamming_distance(h1: str | int, h2: str | int) -> int:
    """Calculate hamming distance using popcount on XOR."""
    return (parse_hash_int(h1) ^ parse_hash_int(h2)).bit_count()


def min_mirror_distance(
    h1: str | int,
    h1_m: str | int,
    h2: str | int,
    h2_m: str | int | None = None,
) -> int:
    """Minimum hamming distance between candidate and reference with mirror support."""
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


def compute_decoded_rgb_hashes_from_bgr(img_bgr: np.ndarray) -> tuple[str, str]:
    """Compute legacy ('{w}x{h}:' + RGB) and canonical ('{w}x{h}_RGB:' + RGB) hashes."""
    h, w = img_bgr.shape[:2]
    if img_bgr.ndim == 3:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    rgb_bytes = rgb.tobytes()
    legacy = hashlib.sha256(f"{w}x{h}:".encode("ascii") + rgb_bytes).hexdigest().lower()
    canonical = hashlib.sha256(f"{w}x{h}_RGB:".encode("ascii") + rgb_bytes).hexdigest().lower()
    return legacy, canonical


def box_iou(b1: list[float], b2: list[float]) -> float:
    """Calculate Intersection over Union (IoU) of two normalized bboxes [cx, cy, w, h]."""
    x1_a = b1[0] - b1[2] / 2.0
    y1_a = b1[1] - b1[3] / 2.0
    x2_a = b1[0] + b1[2] / 2.0
    y2_a = b1[1] + b1[3] / 2.0

    x1_b = b2[0] - b2[2] / 2.0
    y1_b = b2[1] - b2[3] / 2.0
    x2_b = b2[0] + b2[2] / 2.0
    y2_b = b2[1] + b2[3] / 2.0

    inter_w = max(0.0, min(x2_a, x2_b) - max(x1_a, x1_b))
    inter_h = max(0.0, min(y2_a, y2_b) - max(y1_a, y1_b))
    inter = inter_w * inter_h

    area_a = b1[2] * b1[3]
    area_b = b2[2] * b2[3]
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def normalize_path_list(
    paths: Union[str, Path, list[Union[str, Path]], tuple[Union[str, Path], ...], None]
) -> list[Path]:
    """Normalize input into a list of Path objects, filtering out empty paths."""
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


def load_json_records(data: Any, context: str) -> list[dict]:
    """
    Permit only explicitly supported array (list of dicts) and {'records': [dicts]} schemas.
    Fail clearly on unsupported container or non-dict array entries.
    """
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        if "records" in data and isinstance(data["records"], list):
            records = data["records"]
        else:
            raise ValueError(
                f"Unsupported container in {context}: "
                f"expected list of dicts or dict with 'records' list of dicts, got {type(data).__name__}"
            )
    else:
        raise ValueError(
            f"Unsupported container in {context}: expected list of dicts or dict with 'records', got {type(data).__name__}"
        )

    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(
                f"Non-dict entry at index {idx} in {context}: expected dict, got {type(item).__name__}"
            )

    return records


def extract_records_from_json(data: Any, context: str = "JSON file") -> list[dict]:
    """Compatibility wrapper calling strict load_json_records."""
    return load_json_records(data, context)


def load_excluded_cohorts(
    paths: list[Path],
) -> tuple[set[str], set[str], set[str], set[str], list[dict]]:
    """
    Extract excluded IDs, file SHA256s, pixel SHA256s, source filename groups, and pHashes.
    """
    excluded_ids: set[str] = set()
    excluded_file_shas: set[str] = set()
    excluded_pixel_shas: set[str] = set()
    excluded_groups: set[str] = set()
    excluded_phashes: list[dict] = []

    for path in paths:
        check_no_symlinks(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        records = load_json_records(data, str(path))
        for r in records:
            rid = r.get("id") or r.get("source_id")
            if rid and isinstance(rid, str):
                s_id = rid.strip()
                if s_id:
                    excluded_ids.add(s_id.casefold())

            for f_key in ("file_sha256", "sha256", "image_sha256"):
                f_val = validate_sha256_hex(r.get(f_key))
                if f_val:
                    excluded_file_shas.add(f_val)

            for p_key in ("pixel_sha256", "rgb_hash", "rgb_sha256", "canonical_pixel_sha256"):
                p_val = validate_sha256_hex(r.get(p_key))
                if p_val:
                    excluded_pixel_shas.add(p_val)

            for g_key in ("source_filename", "source_filename_group"):
                g_val = r.get(g_key)
                if isinstance(g_val, str) and g_val.strip():
                    excluded_groups.add(source_filename_group(g_val))
            prov = r.get("provenance")
            if isinstance(prov, dict):
                p_src = prov.get("source_filename") or prov.get("source_id")
                if isinstance(p_src, str) and p_src.strip():
                    excluded_groups.add(source_filename_group(p_src))

            curation = r.get("curation")
            if isinstance(curation, dict):
                c_id = curation.get("id") or curation.get("source_id")
                if c_id and isinstance(c_id, str) and c_id.strip():
                    excluded_ids.add(c_id.strip().casefold())
                for f_key in ("file_sha256", "sha256", "image_sha256"):
                    f_val = validate_sha256_hex(curation.get(f_key))
                    if f_val:
                        excluded_file_shas.add(f_val)
                for p_key in ("pixel_sha256", "rgb_hash", "rgb_sha256", "canonical_pixel_sha256"):
                    p_val = validate_sha256_hex(curation.get(p_key))
                    if p_val:
                        excluded_pixel_shas.add(p_val)

            ph = r.get("phash")
            if ph:
                ph_m = r.get("phash_mirror") or ph
                excluded_phashes.append({
                    "id": str(rid or "excluded"),
                    "phash": ph,
                    "phash_mirror": ph_m,
                    "phash_int": parse_hash_int(ph),
                    "phash_mirror_int": parse_hash_int(ph_m),
                    "type": "excluded",
                })

    return excluded_ids, excluded_file_shas, excluded_pixel_shas, excluded_groups, excluded_phashes


def load_base_manifest(
    path: Path,
) -> tuple[set[str], set[str], set[str], set[str], list[dict]]:
    """Load base manifest IDs, file SHAs, pixel SHAs, groups, and pHashes."""
    check_no_symlinks(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = load_json_records(data, str(path))

    base_ids: set[str] = set()
    base_file_shas: set[str] = set()
    base_pixel_shas: set[str] = set()
    base_groups: set[str] = set()
    base_records: list[dict] = []

    for r in records:
        rid = r.get("id")
        if rid and isinstance(rid, str):
            base_ids.add(rid.strip().casefold())

        for f_key in ("sha256", "file_sha256", "image_sha256"):
            f_val = validate_sha256_hex(r.get(f_key))
            if f_val:
                base_file_shas.add(f_val)

        for p_key in ("pixel_sha256", "rgb_hash", "rgb_sha256"):
            p_val = validate_sha256_hex(r.get(p_key))
            if p_val:
                base_pixel_shas.add(p_val)

        for g_key in ("source_filename", "source_filename_group"):
            g_val = r.get(g_key)
            if isinstance(g_val, str) and g_val.strip():
                base_groups.add(source_filename_group(g_val))
        prov = r.get("provenance")
        if isinstance(prov, dict):
            p_src = prov.get("source_filename") or prov.get("source_id")
            if isinstance(p_src, str) and p_src.strip():
                base_groups.add(source_filename_group(p_src))

        ph = r.get("phash")
        if ph:
            ph_m = r.get("phash_mirror") or ph
            base_records.append({
                "id": str(rid or "base"),
                "phash": ph,
                "phash_mirror": ph_m,
                "phash_int": parse_hash_int(ph),
                "phash_mirror_int": parse_hash_int(ph_m),
                "type": "base",
            })

    return base_ids, base_file_shas, base_pixel_shas, base_groups, base_records


def load_index_file(
    path: Path, index_type: str = "index"
) -> tuple[set[str], set[str], list[dict]]:
    """Load base or protected index file extracting file SHAs, pixel SHAs, and pHashes."""
    check_no_symlinks(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = load_json_records(data, str(path))

    file_shas: set[str] = set()
    pixel_shas: set[str] = set()
    phashes: list[dict] = []

    for r in records:
        for f_key in ("file_sha256", "image_sha256", "sha256"):
            f_val = validate_sha256_hex(r.get(f_key))
            if f_val:
                file_shas.add(f_val)

        for p_key in ("pixel_sha256", "rgb_hash", "rgb_sha256", "canonical_pixel_sha256"):
            p_val = validate_sha256_hex(r.get(p_key))
            if p_val:
                pixel_shas.add(p_val)

        ph = r.get("phash")
        if ph:
            ph_m = r.get("phash_mirror") or ph
            rid = str(r.get("id") or r.get("image") or index_type)
            phashes.append({
                "id": rid,
                "phash": ph,
                "phash_mirror": ph_m,
                "phash_int": parse_hash_int(ph),
                "phash_mirror_int": parse_hash_int(ph_m),
                "type": index_type,
            })

    return file_shas, pixel_shas, phashes


def render_contact_sheets(selected: list[dict], output_dir: Path) -> None:
    """
    Render paired raw-NN.jpg and overlay-NN.jpg contact sheets.
    8 images/page at 2 columns x 4 rows, each cell 640x510 (thumbnail max 620x460 preserving ratio).
    Overlay green hat (0) / red person (1), number boxes.
    Re-opens only the current photo per cell to avoid retaining full images in memory.
    """
    total = len(selected)
    if total == 0:
        return

    num_pages = (total + 7) // 8
    for page_idx in range(num_pages):
        page_num = page_idx + 1
        page_items = selected[page_idx * 8 : (page_idx + 1) * 8]

        # 2 cols x 4 rows => 1280 wide, 2040 high
        raw_sheet = np.full((2040, 1280, 3), 235, dtype=np.uint8)
        overlay_sheet = np.full((2040, 1280, 3), 235, dtype=np.uint8)

        for cell_idx in range(8):
            r = cell_idx // 2
            c = cell_idx % 2
            cell_x = c * 640
            cell_y = r * 510

            header_h = 32
            title_y_start = cell_y
            title_y_end = cell_y + header_h

            if cell_idx < len(page_items):
                cand = page_items[cell_idx]
                review_idx = page_idx * 8 + cell_idx + 1
                cand_id = str(cand["id"])
                boxes = cand.get("mapped_boxes", [])
                c0_cnt = cand["class_counts"]["0"]
                c1_cnt = cand["class_counts"]["1"]

                title_text = f"#{review_idx} {cand_id} (heads={len(boxes)}, hat={c0_cnt}, person={c1_cnt})"

                for canvas in (raw_sheet, overlay_sheet):
                    canvas[title_y_start:title_y_end, cell_x : cell_x + 640] = (45, 45, 45)
                    cv2.putText(
                        canvas,
                        title_text,
                        (cell_x + 10, cell_y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (245, 245, 245),
                        1,
                        cv2.LINE_AA,
                    )

                # Reopen only current selected photo from disk
                img_path = Path(cand["image"])
                img_bytes = img_path.read_bytes()
                img_bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                if img_bgr is None:
                    raise RuntimeError(f"Failed to decode image during contact sheet rendering: {img_path}")

                h_orig, w_orig = img_bgr.shape[:2]

                # Max thumbnail 620x460 preserving aspect ratio
                scale = min(620.0 / w_orig, 460.0 / h_orig)
                tw = max(1, int(round(w_orig * scale)))
                th = max(1, int(round(h_orig * scale)))

                thumb_interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                img_thumb = cv2.resize(img_bgr, (tw, th), interpolation=thumb_interp)

                # Center within 640 x 478 remaining area
                avail_h = 510 - header_h
                img_x = cell_x + (640 - tw) // 2
                img_y = title_y_end + (avail_h - th) // 2

                # Raw sheet: thumbnail only, no labels
                raw_sheet[img_y : img_y + th, img_x : img_x + tw] = img_thumb

                # Overlay sheet: green=0, red=1, numbered boxes
                overlay_thumb = img_thumb.copy()
                for b_idx, b in enumerate(boxes):
                    cid = b["class_id"]
                    color = (0, 230, 0) if cid == 0 else (0, 0, 230)
                    cx, cy, nw, nh = b["bbox"]

                    bx1 = max(0, min(tw - 1, int(round((cx - nw / 2.0) * tw))))
                    by1 = max(0, min(th - 1, int(round((cy - nh / 2.0) * th))))
                    bx2 = max(0, min(tw - 1, int(round((cx + nw / 2.0) * tw))))
                    by2 = max(0, min(th - 1, int(round((cy + nh / 2.0) * th))))

                    cv2.rectangle(overlay_thumb, (bx1, by1), (bx2, by2), color, 2)
                    box_lbl = str(b_idx + 1)
                    ty = max(12, by1 - 3)
                    cv2.putText(
                        overlay_thumb,
                        box_lbl,
                        (bx1 + 2, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                        cv2.LINE_AA,
                    )

                overlay_sheet[img_y : img_y + th, img_x : img_x + tw] = overlay_thumb

            else:
                # Empty cell placeholder
                for canvas in (raw_sheet, overlay_sheet):
                    canvas[title_y_start:title_y_end, cell_x : cell_x + 640] = (90, 90, 90)
                    cv2.putText(
                        canvas,
                        "[EMPTY]",
                        (cell_x + 10, cell_y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (200, 200, 200),
                        1,
                        cv2.LINE_AA,
                    )

        raw_filename = output_dir / f"raw-{page_num:02d}.jpg"
        overlay_filename = output_dir / f"overlay-{page_num:02d}.jpg"

        raw_rgb = cv2.cvtColor(raw_sheet, cv2.COLOR_BGR2RGB)
        Image.fromarray(raw_rgb).save(raw_filename, format="JPEG", quality=92)

        overlay_rgb = cv2.cvtColor(overlay_sheet, cv2.COLOR_BGR2RGB)
        Image.fromarray(overlay_rgb).save(overlay_filename, format="JPEG", quality=92)


def prepare(
    candidates: str | Path,
    base_manifest: str | Path,
    base_index: str | Path,
    protected_index: str | Path,
    excluded_json: Union[str, Path, list[Union[str, Path]], tuple[Union[str, Path], ...], None] = None,
    output: str | Path | None = None,
    limit: int = 600,
    seed: int = 20261108,
) -> dict:
    """
    Prepare visual review packet for construction candidates:
    - Verifies paths, symlinks, path collisions, and immutability before and after.
    - Selects up to limit (default 600) candidates.
    - Scalable two-pass pipeline: cheap metadata ranking pass first, then lazy evaluation of ranked rows.
    - Selection is NOT semantic acceptance, import, or evidence of model improvement.
    """
    if isinstance(limit, bool) or type(limit) is not int or limit <= 0:
        raise ValueError(f"limit must be a genuine positive integer, got {limit!r}")

    if output is None:
        raise ValueError("Output directory is required")

    cand_path = Path(candidates)
    base_man_path = Path(base_manifest)
    base_idx_path = Path(base_index)
    prot_idx_path = Path(protected_index)
    excluded_paths = normalize_path_list(excluded_json)
    out_dir = Path(output)

    # 1. Path safety checks
    all_input_paths = [cand_path, base_man_path, base_idx_path, prot_idx_path, *excluded_paths]
    check_no_symlinks(out_dir, *all_input_paths)
    check_path_collision(out_dir, all_input_paths)

    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: '{out_dir}'")

    for inp in all_input_paths:
        if not inp.is_file():
            raise FileNotFoundError(f"Input file not found: '{inp}'")

    # Record input file hashes before execution
    hashes_before = {str(p.resolve()): compute_file_sha256(p) for p in all_input_paths}

    # 2. Load candidate records using strict container validation
    cand_base_dir = cand_path.resolve().parent
    with open(cand_path, "r", encoding="utf-8") as f:
        cand_raw = json.load(f)
    candidate_rows = load_json_records(cand_raw, str(cand_path))

    # 3. Load base manifest, indices, and exclusions
    base_ids, base_file_shas, base_pixel_shas, base_groups, base_records = load_base_manifest(base_man_path)
    base_idx_file_shas, base_idx_pixel_shas, base_idx_records = load_index_file(base_idx_path, "base_index")
    prot_idx_file_shas, prot_idx_pixel_shas, prot_idx_records = load_index_file(prot_idx_path, "protected_index")
    (
        excl_ids,
        excl_file_shas,
        excl_pixel_shas,
        excl_groups,
        excl_records,
    ) = load_excluded_cohorts(excluded_paths)

    # Aggregate exclusion sets
    all_forbidden_ids = base_ids | excl_ids
    all_forbidden_file_shas = base_file_shas | base_idx_file_shas | prot_idx_file_shas | excl_file_shas
    all_forbidden_pixel_shas = base_pixel_shas | base_idx_pixel_shas | prot_idx_pixel_shas | excl_pixel_shas
    all_forbidden_groups = base_groups | excl_groups
    all_reference_phashes = base_records + base_idx_records + prot_idx_records + excl_records

    rejection_reasons: dict[str, int] = collections.defaultdict(int)
    rejected_list: list[dict] = []

    def record_reject(cid: str, src_name: str, reason: str, details: str) -> None:
        rejection_reasons[reason] += 1
        rejected_list.append({
            "id": cid,
            "source_filename": src_name,
            "reason": reason,
            "details": details,
        })

    # 4. Pass 1: Cheap metadata filtering & ranking pass (NO image/label reads or decoding)
    seen_cand_ids: set[str] = set()
    metadata_eligible_candidates: list[dict] = []
    metadata_rejects_count = 0

    for row in candidate_rows:
        cid = row.get("id")
        if not is_safe_id(cid):
            record_reject(str(cid), "unknown", "unsafe_id", f"Unsafe or missing ID token: {cid!r}")
            continue
        cid = str(cid)

        if cid in seen_cand_ids:
            raise ValueError(f"Duplicate candidate ID in input: '{cid}'")
        seen_cand_ids.add(cid)

        src_filename = str(row.get("source_filename") or row.get("image") or cid)
        src_group = source_filename_group(src_filename)

        # ID exclusions
        if cid.casefold() in all_forbidden_ids:
            record_reject(cid, src_filename, "excluded_id", "ID found in base or excluded cohorts")
            continue

        # Group exclusions
        if src_group in all_forbidden_groups:
            record_reject(cid, src_filename, "excluded_source_filename_group", f"Group '{src_group}' in base/excluded")
            continue

        # Declared hashes validation: missing/invalid must reject/HOLD
        declared_fsha = row.get("file_sha256")
        if not isinstance(declared_fsha, str) or not HEX_64_REGEX.fullmatch(declared_fsha.strip()):
            record_reject(
                cid,
                src_filename,
                "missing_or_invalid_declared_file_sha256",
                f"file_sha256 missing or malformed: {declared_fsha!r}",
            )
            continue
        declared_fsha = declared_fsha.strip().lower()

        declared_psha = row.get("pixel_sha256")
        if not isinstance(declared_psha, str) or not HEX_64_REGEX.fullmatch(declared_psha.strip()):
            record_reject(
                cid,
                src_filename,
                "missing_or_invalid_declared_pixel_sha256",
                f"pixel_sha256 missing or malformed: {declared_psha!r}",
            )
            continue
        declared_psha = declared_psha.strip().lower()

        declared_lsha = row.get("label_sha256")
        if not isinstance(declared_lsha, str) or not HEX_64_REGEX.fullmatch(declared_lsha.strip()):
            record_reject(
                cid,
                src_filename,
                "missing_or_invalid_declared_label_sha256",
                f"label_sha256 missing or malformed: {declared_lsha!r}",
            )
            continue
        declared_lsha = declared_lsha.strip().lower()

        # Fast exclusions against base/protected/excluded
        if declared_fsha in all_forbidden_file_shas:
            record_reject(cid, src_filename, "exact_file_sha_duplicate", "Declared file SHA in base/protected/excluded")
            continue

        if declared_psha in all_forbidden_pixel_shas:
            record_reject(cid, src_filename, "exact_pixel_sha_duplicate", "Declared pixel SHA in base/protected/excluded")
            continue

        # Dimension checks
        w = row.get("width")
        h = row.get("height")
        if isinstance(w, bool) or isinstance(h, bool) or type(w) is not int or type(h) is not int or w <= 0 or h <= 0:
            record_reject(cid, src_filename, "invalid_dimensions", f"Dimensions invalid: w={w}, h={h}")
            continue

        # Class counts: counts must be nonnegative genuine integers, not bool, float, or str
        raw_cc = row.get("class_counts")
        if not isinstance(raw_cc, dict):
            metadata_rejects_count += 1
            record_reject(cid, src_filename, "invalid_class_counts", "class_counts must be a dict")
            continue

        valid_cc = True
        cc_err = ""
        for k, v in raw_cc.items():
            if str(k) not in ("0", "1"):
                valid_cc = False
                cc_err = f"Unexpected class count key: {k!r}"
                break
            if isinstance(v, bool) or type(v) is not int or v < 0:
                valid_cc = False
                cc_err = f"Counts must be nonnegative genuine integers, not bool, fractional floats or truncated strings, got {v!r}"
                break
        if not valid_cc:
            metadata_rejects_count += 1
            record_reject(cid, src_filename, "invalid_class_counts", cc_err)
            continue

        c0_decl = int(raw_cc.get("0", raw_cc.get(0, 0)))
        c1_decl = int(raw_cc.get("1", raw_cc.get(1, 0)))
        total_decl_heads = c0_decl + c1_decl

        # Metadata shortlist: no empty labels, >=1 hat, 2..24 total heads
        if total_decl_heads < 2 or total_decl_heads > 24:
            metadata_rejects_count += 1
            record_reject(cid, src_filename, "metadata_heads_out_of_range", f"Total heads {total_decl_heads} not in 2..24")
            continue
        if c0_decl < 1:
            metadata_rejects_count += 1
            record_reject(cid, src_filename, "metadata_no_hat", f"Must have >= 1 hat, found {c0_decl}")
            continue

        # Validate mapped_boxes metadata structure and box types
        raw_boxes = row.get("mapped_boxes")
        if not isinstance(raw_boxes, list):
            metadata_rejects_count += 1
            record_reject(cid, src_filename, "malformed_mapped_boxes", f"mapped_boxes must be list, got {type(raw_boxes).__name__}")
            continue

        boxes_ok = True
        box_err = ""
        parsed_meta_boxes: list[dict] = []
        small_heads_count = 0
        tol = 1e-6
        for b_idx, b in enumerate(raw_boxes):
            if not isinstance(b, dict):
                boxes_ok = False
                box_err = f"mapped_boxes[{b_idx}] is not a dict"
                break
            cid_box = b.get("class_id")
            if isinstance(cid_box, bool) or type(cid_box) is not int or cid_box not in (0, 1):
                boxes_ok = False
                box_err = f"mapped_boxes[{b_idx}] invalid class_id: {cid_box!r}"
                break
            bbox = b.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                boxes_ok = False
                box_err = f"mapped_boxes[{b_idx}] bbox must have length 4"
                break
            if any(isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(coord) for coord in bbox):
                boxes_ok = False
                box_err = f"mapped_boxes[{b_idx}] bbox non-finite coordinates"
                break
            xc, yc, bw, bh = [float(x) for x in bbox]
            if bw <= 0.0 or bh <= 0.0:
                boxes_ok = False
                box_err = f"mapped_boxes[{b_idx}] non-positive dimensions"
                break
            if xc < -tol or xc > 1.0 + tol or yc < -tol or yc > 1.0 + tol:
                boxes_ok = False
                box_err = f"mapped_boxes[{b_idx}] center out of bounds"
                break
            x1 = xc - bw / 2.0
            y1 = yc - bh / 2.0
            x2 = xc + bw / 2.0
            y2 = yc + bh / 2.0
            if x1 < -tol or y1 < -tol or x2 > 1.0 + tol or y2 > 1.0 + tol:
                boxes_ok = False
                box_err = f"mapped_boxes[{b_idx}] edges out of bounds"
                break
            min_side = min(bw * w, bh * h)
            if min_side < 8.0:
                boxes_ok = False
                box_err = f"mapped_boxes[{b_idx}] side < 8px ({min_side:.2f}px)"
                break
            if 8.0 <= min_side <= 32.0:
                small_heads_count += 1
            parsed_meta_boxes.append({"class_id": cid_box, "bbox": [xc, yc, bw, bh]})

        if not boxes_ok:
            metadata_rejects_count += 1
            reason = "head_box_side_too_small_under_8px" if "side < 8px" in box_err else "invalid_label_geometry"
            record_reject(cid, src_filename, reason, box_err)
            continue

        if len(parsed_meta_boxes) != total_decl_heads:
            metadata_rejects_count += 1
            record_reject(cid, src_filename, "class_count_mismatch", f"Box count {len(parsed_meta_boxes)} != declared {total_decl_heads}")
            continue

        b_c0 = sum(1 for b in parsed_meta_boxes if b["class_id"] == 0)
        b_c1 = sum(1 for b in parsed_meta_boxes if b["class_id"] == 1)
        if b_c0 != c0_decl or b_c1 != c1_decl:
            metadata_rejects_count += 1
            record_reject(cid, src_filename, "class_count_mismatch", f"Box counts (0:{b_c0}, 1:{b_c1}) != declared (0:{c0_decl}, 1:{c1_decl})")
            continue

        # Check opposite-class overlap on metadata boxes
        opp_overlap = False
        for i in range(len(parsed_meta_boxes)):
            for j in range(i + 1, len(parsed_meta_boxes)):
                if parsed_meta_boxes[i]["class_id"] != parsed_meta_boxes[j]["class_id"]:
                    if box_iou(parsed_meta_boxes[i]["bbox"], parsed_meta_boxes[j]["bbox"]) >= 0.8:
                        opp_overlap = True
                        break
            if opp_overlap:
                break
        if opp_overlap:
            metadata_rejects_count += 1
            record_reject(cid, src_filename, "opposite_class_overlap_iou_ge_0_8", "Opposite-class boxes overlap at IoU >= 0.8")
            continue

        # Compute deterministic ranking sort key
        is_mixed = 1 if (c0_decl > 0 and c1_decl > 0) else 0
        sort_key = (-is_mixed, -small_heads_count, -total_decl_heads, cid)

        metadata_eligible_candidates.append({
            "row": row,
            "id": cid,
            "source_filename": src_filename,
            "source_filename_group": src_group,
            "declared_file_sha256": declared_fsha,
            "declared_pixel_sha256": declared_psha,
            "declared_label_sha256": declared_lsha,
            "width": w,
            "height": h,
            "class_counts": {"0": c0_decl, "1": c1_decl},
            "total_heads": total_decl_heads,
            "small_heads_count": small_heads_count,
            "is_mixed": is_mixed,
            "mapped_boxes": parsed_meta_boxes,
            "_sort_key": sort_key,
        })

    # 5. Deterministic ranking pass on metadata
    metadata_eligible_candidates.sort(key=lambda c: c["_sort_key"])

    # 6. Pass 2: Lazy verification & selection loop (only decode/inspect rows as needed)
    selected: list[dict] = []
    selected_groups: set[str] = set()
    selected_file_shas: set[str] = set()
    selected_pixel_shas: set[str] = set()
    selected_phashes: list[dict] = []
    inspected_images_count = 0

    for cand_meta in metadata_eligible_candidates:
        if len(selected) >= limit:
            break

        cid = cand_meta["id"]
        src_filename = cand_meta["source_filename"]
        s_grp = cand_meta["source_filename_group"]
        declared_fsha = cand_meta["declared_file_sha256"]
        declared_psha = cand_meta["declared_pixel_sha256"]
        declared_lsha = cand_meta["declared_label_sha256"]
        row = cand_meta["row"]
        w = cand_meta["width"]
        h = cand_meta["height"]

        # Dynamic group deduplication
        if s_grp in selected_groups:
            record_reject(
                cid,
                src_filename,
                "same_original_source_filename_variant_already_selected",
                f"Source group '{s_grp}' already selected",
            )
            continue

        # Dynamic declared hash deduplication
        if declared_fsha in selected_file_shas:
            record_reject(cid, src_filename, "exact_duplicate_already_selected", "Declared file SHA already selected")
            continue

        if declared_psha in selected_pixel_shas:
            record_reject(cid, src_filename, "exact_duplicate_already_selected", "Declared pixel SHA already selected")
            continue

        # Provenance / License check
        src_page = row.get("source_page")
        src_url = row.get("source_url")
        lic = row.get("license")
        if not src_page or not isinstance(src_page, str) or not src_page.strip():
            record_reject(cid, src_filename, "HOLD_missing_source_page", "source_page required")
            continue
        if not src_url or not isinstance(src_url, str) or not src_url.strip():
            record_reject(cid, src_filename, "HOLD_missing_source_url", "source_url required")
            continue
        if not lic or not isinstance(lic, str) or not lic.strip():
            record_reject(cid, src_filename, "HOLD_missing_license", "license required")
            continue

        # License evidence check: declared digest must be valid 64-hex SHA-256
        lic_ev = row.get("license_evidence")
        if not isinstance(lic_ev, dict):
            record_reject(cid, src_filename, "HOLD_missing_license_evidence", "license_evidence must be dict")
            continue
        lic_rel_path = lic_ev.get("path")
        if not lic_rel_path or not isinstance(lic_rel_path, str) or not lic_rel_path.strip():
            record_reject(cid, src_filename, "HOLD_missing_license_evidence_path", "license_evidence.path required")
            continue

        declared_lic_sha = lic_ev.get("sha256") or lic_ev.get("file_sha256")
        if not isinstance(declared_lic_sha, str) or not HEX_64_REGEX.fullmatch(declared_lic_sha.strip()):
            record_reject(
                cid,
                src_filename,
                "HOLD_missing_or_invalid_declared_license_evidence_sha256",
                f"Declared license evidence digest missing or malformed: {declared_lic_sha!r}",
            )
            continue
        declared_lic_sha = declared_lic_sha.strip().lower()

        lic_file_path = Path(lic_rel_path)
        if not lic_file_path.is_absolute():
            lic_file_path = (cand_base_dir / lic_file_path).resolve()
        else:
            lic_file_path = lic_file_path.resolve()

        try:
            check_no_symlinks(lic_file_path)
        except ValueError as e:
            record_reject(cid, src_filename, "HOLD_license_evidence_symlink", str(e))
            continue
        if not lic_file_path.is_file():
            record_reject(cid, src_filename, "HOLD_license_evidence_file_missing", f"File missing: {lic_file_path}")
            continue

        actual_lic_sha = compute_file_sha256(lic_file_path)
        if actual_lic_sha != declared_lic_sha:
            record_reject(
                cid,
                src_filename,
                "HOLD_license_evidence_sha_mismatch",
                f"Expected {declared_lic_sha}, got {actual_lic_sha}",
            )
            continue

        # Resolve image and label paths to ABSOLUTE Paths
        img_rel = row.get("image")
        lbl_rel = row.get("label")
        if not img_rel or not isinstance(img_rel, str) or not lbl_rel or not isinstance(lbl_rel, str):
            record_reject(cid, src_filename, "malformed_structure", "Missing image or label path")
            continue

        img_path = Path(img_rel)
        if not img_path.is_absolute():
            img_path = (cand_base_dir / img_path).resolve()
        else:
            img_path = img_path.resolve()

        lbl_path = Path(lbl_rel)
        if not lbl_path.is_absolute():
            lbl_path = (cand_base_dir / lbl_path).resolve()
        else:
            lbl_path = lbl_path.resolve()

        try:
            check_no_symlinks(img_path, lbl_path)
        except ValueError as e:
            record_reject(cid, src_filename, "symlink_detected", str(e))
            continue

        if not img_path.is_file():
            record_reject(cid, src_filename, "missing_image_file", f"Image not found: {img_path}")
            continue
        if not lbl_path.is_file():
            record_reject(cid, src_filename, "missing_label_file", f"Label not found: {lbl_path}")
            continue

        # Check label bytes & CRLF normalization
        raw_lbl_bytes = lbl_path.read_bytes()
        actual_lbl_sha = hashlib.sha256(raw_lbl_bytes).hexdigest().lower()
        lf_lbl_bytes = raw_lbl_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        lf_lbl_sha = hashlib.sha256(lf_lbl_bytes).hexdigest().lower()

        if declared_lsha != actual_lbl_sha and declared_lsha != lf_lbl_sha:
            record_reject(
                cid,
                src_filename,
                "label_sha256_mismatch",
                f"Declared {declared_lsha} matches neither raw {actual_lbl_sha} nor LF {lf_lbl_sha}",
            )
            continue

        # Parse & validate YOLO lines from file
        try:
            lbl_text = lf_lbl_bytes.decode("utf-8")
        except UnicodeDecodeError:
            record_reject(cid, src_filename, "invalid_label_encoding", "Label bytes not UTF-8")
            continue

        lbl_lines = [l.strip() for l in lbl_text.splitlines() if l.strip()]
        tol = 1e-6
        file_boxes: list[dict] = []
        actual_counts = {"0": 0, "1": 0}
        file_geom_ok = True
        file_geom_err = ""
        for l_idx, line in enumerate(lbl_lines, 1):
            toks = line.split()
            if len(toks) != 5:
                file_geom_ok = False
                file_geom_err = f"Line {l_idx} has {len(toks)} tokens, expected 5"
                break
            try:
                nums = [float(t) for t in toks]
            except ValueError:
                file_geom_ok = False
                file_geom_err = f"Line {l_idx} has non-numeric token"
                break
            if any(not math.isfinite(v) for v in nums):
                file_geom_ok = False
                file_geom_err = f"Line {l_idx} has non-finite value"
                break
            cls_f, xc, yc, bw, bh = nums
            cls_i = int(cls_f)
            if cls_f != cls_i or cls_i not in (0, 1):
                file_geom_ok = False
                file_geom_err = f"Line {l_idx} invalid class {cls_f}"
                break
            if bw <= 0.0 or bh <= 0.0:
                file_geom_ok = False
                file_geom_err = f"Line {l_idx} non-positive dimension"
                break
            if xc < -tol or xc > 1.0 + tol or yc < -tol or yc > 1.0 + tol:
                file_geom_ok = False
                file_geom_err = f"Line {l_idx} center out of bounds"
                break
            x1 = xc - bw / 2.0
            y1 = yc - bh / 2.0
            x2 = xc + bw / 2.0
            y2 = yc + bh / 2.0
            if x1 < -tol or y1 < -tol or x2 > 1.0 + tol or y2 > 1.0 + tol:
                file_geom_ok = False
                file_geom_err = f"Line {l_idx} edges out of bounds"
                break
            actual_counts[str(cls_i)] += 1
            file_boxes.append({"class_id": cls_i, "bbox": [xc, yc, bw, bh]})

        if not file_geom_ok:
            record_reject(cid, src_filename, "invalid_label_geometry", file_geom_err)
            continue

        if actual_counts != cand_meta["class_counts"]:
            record_reject(
                cid,
                src_filename,
                "class_count_mismatch",
                f"Label file counts {actual_counts} != declared {cand_meta['class_counts']}",
            )
            continue

        # Verify image bytes and compute actual file SHA
        actual_img_bytes = img_path.read_bytes()
        actual_fsha = hashlib.sha256(actual_img_bytes).hexdigest().lower()
        if actual_fsha != declared_fsha:
            record_reject(
                cid,
                src_filename,
                "raw_byte_hash_mismatch",
                f"Declared file SHA {declared_fsha} != actual {actual_fsha}",
            )
            continue

        if actual_fsha in all_forbidden_file_shas or actual_fsha in selected_file_shas:
            record_reject(cid, src_filename, "exact_file_sha_duplicate", "File SHA in base/protected/excluded/selected")
            continue

        inspected_images_count += 1
        if (inspected_images_count > 0 and inspected_images_count % 100 == 0) or (len(selected) > 0 and len(selected) % 50 == 0):
            print(
                f"[Progress] Inspected: {inspected_images_count}/{len(metadata_eligible_candidates)}, "
                f"Selected: {len(selected)}/{limit}",
                file=sys.stderr,
            )

        # Decode image and check dimensions
        nparr = np.frombuffer(actual_img_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            record_reject(cid, src_filename, "corrupt_image_decode", "cv2.imdecode failed")
            continue

        act_h, act_w = img_bgr.shape[:2]
        if act_w != w or act_h != h:
            record_reject(
                cid,
                src_filename,
                "image_dimension_mismatch",
                f"Image shape {act_w}x{act_h} != declared {w}x{h}",
            )
            continue

        # Compute decoded RGB hashes
        legacy_psha, canon_psha = compute_decoded_rgb_hashes_from_bgr(img_bgr)
        if declared_psha not in (legacy_psha, canon_psha):
            record_reject(
                cid,
                src_filename,
                "pixel_sha256_mismatch",
                f"Declared pixel SHA {declared_psha} matches neither legacy nor canonical",
            )
            continue

        if (
            legacy_psha in all_forbidden_pixel_shas
            or canon_psha in all_forbidden_pixel_shas
            or legacy_psha in selected_pixel_shas
            or canon_psha in selected_pixel_shas
        ):
            record_reject(cid, src_filename, "exact_pixel_sha_duplicate", "Decoded RGB in base/protected/excluded/selected")
            continue

        # Compute pHash and mirror
        phash = compute_phash_from_bgr(img_bgr)
        phash_m = compute_phash_mirror_from_bgr(img_bgr)
        ph_int = parse_hash_int(phash)
        ph_m_int = parse_hash_int(phash_m)

        # Compare minimum hamming distance across base/protected/excluded references
        min_ref_dist = 999
        nearest_ref: Optional[dict] = None
        for ref in all_reference_phashes:
            d = min_mirror_distance(
                ph_int,
                ph_m_int,
                ref["phash_int"],
                ref.get("phash_mirror_int"),
            )
            if d < min_ref_dist:
                min_ref_dist = d
                nearest_ref = {"id": ref["id"], "distance": int(d), "type": ref.get("type", "reference")}

        # Conservatively HOLD matches <= 10 bits
        if min_ref_dist <= 10:
            ref_id = nearest_ref["id"] if nearest_ref else "unknown"
            record_reject(
                cid,
                src_filename,
                "HOLD_phash_near_reference",
                f"pHash distance {min_ref_dist} <= 10 to {ref_id}",
            )
            continue

        # Dynamic pHash distance against previously selected
        min_sel_dist = 999
        nearest_sel: Optional[dict] = None
        for s in selected_phashes:
            d = min_mirror_distance(
                ph_int,
                ph_m_int,
                s["phash_int"],
                s["phash_mirror_int"],
            )
            if d < min_sel_dist:
                min_sel_dist = d
                nearest_sel = {"id": s["id"], "distance": int(d), "type": "selected"}

        if min_sel_dist <= 10:
            nearest_sel_id = nearest_sel["id"] if nearest_sel else "unknown"
            record_reject(
                cid,
                src_filename,
                "HOLD_phash_near_selected",
                f"pHash distance {min_sel_dist} <= 10 to selected {nearest_sel_id}",
            )
            continue

        # Update nearest reference if selected candidate is closer than base/protected
        if nearest_sel and (nearest_ref is None or min_sel_dist < nearest_ref["distance"]):
            nearest_ref = nearest_sel

        # Build clean selected entry with resolved absolute paths (NO _bgr_img retained)
        cand_entry = {
            "id": cid,
            "image": str(img_path.resolve()),
            "label": str(lbl_path.resolve()),
            "file_sha256": actual_fsha,
            "pixel_sha256": legacy_psha,
            "canonical_pixel_sha256": canon_psha,
            "label_sha256": declared_lsha,
            "actual_label_sha256": actual_lbl_sha,
            "width": w,
            "height": h,
            "source_filename": src_filename,
            "source_filename_group": s_grp,
            "source_split": row.get("source_split"),
            "source_page": src_page,
            "source_url": src_url,
            "mirror_page": row.get("mirror_page"),
            "mirror_revision": row.get("mirror_revision"),
            "license": lic,
            "license_evidence": {
                "path": str(lic_file_path.resolve()),
                "sha256": actual_lic_sha,
            },
            "mapped_boxes": cand_meta["mapped_boxes"],
            "class_counts": cand_meta["class_counts"],
            "actual_box_count": cand_meta["total_heads"],
            "phash": phash,
            "phash_mirror": phash_m,
            "score_details": {
                "is_mixed": bool(cand_meta["is_mixed"]),
                "small_heads_count": cand_meta["small_heads_count"],
                "total_heads": cand_meta["total_heads"],
            },
            "nearest_reference": nearest_ref,
            "accepted": False,
            "imported": False,
            "project_split": None,
            "annotation_review_status": "PENDING",
            "scene_review_status": "PENDING",
            "pending_visual_review": True,
        }

        selected.append(cand_entry)
        selected_groups.add(s_grp)
        selected_file_shas.add(actual_fsha)
        selected_pixel_shas.add(legacy_psha)
        selected_pixel_shas.add(canon_psha)
        selected_phashes.append({
            "id": cid,
            "phash_int": ph_int,
            "phash_mirror_int": ph_m_int,
        })

    # 7. Create output directory and write artifacts
    out_dir.mkdir(parents=True, exist_ok=False)

    # Render contact sheets (reopening only current photo per cell)
    render_contact_sheets(selected, out_dir)

    records_file = out_dir / "records.json"
    with open(records_file, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)

    # Sort rejected list deterministically by ID
    rejected_list.sort(key=lambda r: r["id"])
    rejected_file = out_dir / "rejected.json"
    with open(rejected_file, "w", encoding="utf-8") as f:
        json.dump(rejected_list, f, indent=2)

    # Compute selection statistics
    total_class_0 = sum(c["class_counts"]["0"] for c in selected)
    total_class_1 = sum(c["class_counts"]["1"] for c in selected)

    # 8. Verify input file immutability
    hashes_after = {str(p.resolve()): compute_file_sha256(p) for p in all_input_paths}
    for p_str, h_before in hashes_before.items():
        h_after = hashes_after.get(p_str)
        if h_before != h_after:
            raise RuntimeError(f"Input file mutated during review preparation: {p_str}")

    # 9. Readback validation: verify selected source image, label, and license bytes remain recorded hashes
    for cand in selected:
        img_p = Path(cand["image"])
        if compute_file_sha256(img_p) != cand["file_sha256"]:
            raise RuntimeError(f"Selected image file mutated on disk after review preparation: {img_p}")
        lbl_p = Path(cand["label"])
        if compute_file_sha256(lbl_p) != cand["actual_label_sha256"]:
            raise RuntimeError(f"Selected label file mutated on disk after review preparation: {lbl_p}")
        lic_p = Path(cand["license_evidence"]["path"])
        if compute_file_sha256(lic_p) != cand["license_evidence"]["sha256"]:
            raise RuntimeError(f"Selected license evidence file mutated on disk after review preparation: {lic_p}")

    summary = {
        "source_pool_count": len(candidate_rows),
        "metadata_rejects_count": metadata_rejects_count,
        "inspected_images_count": inspected_images_count,
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "selected_count": len(selected),
        "requested_limit": limit,
        "achieved_count": len(selected),
        "selected_labels_per_class": {"0": total_class_0, "1": total_class_1},
        "input_hashes_before": hashes_before,
        "input_hashes_after": hashes_after,
        "source_immutability_verified": True,
        "selected_source_immutability_verified": True,
        "model_improvement_proven": False,
        "disclaimer": "Selection is NOT semantic acceptance, import, or evidence of model improvement.",
    }

    summary_file = out_dir / "summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scalable local visual review packet builder for construction candidates."
    )
    parser.add_argument("--candidates", required=True, type=Path, help="Path to candidates.json")
    parser.add_argument("--base-manifest", required=True, type=Path, help="Path to base manifest.json")
    parser.add_argument("--base-index", required=True, type=Path, help="Path to base index.json")
    parser.add_argument("--protected-index", required=True, type=Path, help="Path to protected index.json")
    parser.add_argument(
        "--excluded-json",
        dest="excluded_json",
        action="append",
        default=None,
        type=Path,
        help="Path to excluded/prior review JSON file (repeatable)",
    )
    parser.add_argument("--output", required=True, type=Path, help="Path to new output directory (must not exist)")
    parser.add_argument("--limit", default=600, type=int, help="Maximum candidates to select (default: 600)")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    summary = prepare(
        candidates=args.candidates,
        base_manifest=args.base_manifest,
        base_index=args.base_index,
        protected_index=args.protected_index,
        excluded_json=args.excluded_json,
        output=args.output,
        limit=args.limit,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
