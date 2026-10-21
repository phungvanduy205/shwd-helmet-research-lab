"""
Export physically combined datasets/shwd_construction_occlusion_v3.

Combines existing datasets/shwd_construction_v2 with:
1. Physical copies of all v2 images and labels (train, val, test) with hash verification.
2. Training synthetic overlays generated from eligible unhelmeted heads in
   helmet_construction_supplement_v1 using render_occlusion from occlusion_objects.
3. Reviewed manual AI real images from occlusion_real_v1 (5 train, 3 challenge test).
4. Heldout synthetic challenge overlays and user regression test challenge cases
   physically stored under docs/model-quality/occlusion-challenge-v1/.
5. Quality report, validation manifest, real-review audit, provenance, data.yaml,
   preview contact sheet, and README.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Strict imports: Fail immediately if dependencies are missing.
# No dummy render fallbacks, no silent signatures with phash=0.
# ---------------------------------------------------------------------------
try:
    from scripts.occlusion_objects import TYPES, render_occlusion  # type: ignore
except ImportError:
    from occlusion_objects import TYPES, render_occlusion  # type: ignore

try:
    from scripts.build_supplement import signature  # type: ignore
except ImportError:
    from build_supplement import signature  # type: ignore

# ---------------------------------------------------------------------------
# Path & Configuration Constants
# ---------------------------------------------------------------------------
CWD = Path.cwd()
REPO_ROOT = CWD if (CWD / "datasets").exists() else Path(__file__).resolve().parent.parent

V2_DIR = REPO_ROOT / "datasets" / "shwd_construction_v2"
OUT_DIR = REPO_ROOT / "datasets" / "shwd_construction_occlusion_v3"
DOCS_CHALLENGE_DIR = REPO_ROOT / "docs" / "model-quality" / "occlusion-challenge-v1"

SUPPLEMENT_MANIFEST_PATH = (
    REPO_ROOT / "datasets" / "helmet_construction_supplement_v1" / "manifest.json"
)
FINGERPRINTS_PATH = (
    REPO_ROOT
    / "datasets"
    / "supplement_sources"
    / "curation_construction_v1"
    / "shwd-fingerprints.json"
)
CANDIDATES_PATH = (
    REPO_ROOT
    / "datasets"
    / "supplement_sources"
    / "occlusion_real_v1"
    / "candidates.json"
)
USER_REGRESSION_PATH = (
    REPO_ROOT / "docs" / "model-quality" / "notebook-20261020" / "camera-crop.png"
)
USER_REGRESSION_SHA = (
    "45e643458b9a55deba8874419ea258b51eb6ff27f8e0ffe5f74f17606ead5c92"
)

# Reviewed manual AI labels (pixel coordinates XYWH at image resolution)
TRAIN_REAL_CANDIDATES: Dict[str, List[List[int]]] = {
    "14422688": [[112, 177, 111, 106]],
    "9491882": [[201, 109, 163, 174]],
    "9227534": [[251, 315, 80, 109]],
    "9227531": [[266, 287, 79, 84], [483, 389, 23, 35]],
    "9171716": [[154, 173, 160, 180]],
}
TRAIN_REAL_GROUP = "nishant-construction"

TEST_CHALLENGE_CANDIDATES: Dict[str, List[List[int]]] = {
    "40097996": [[250, 385, 69, 76]],
    "40059289": [[331, 260, 74, 93]],
    "34668592": [[468, 79, 80, 211], [282, 230, 91, 115], [194, 303, 63, 82]],
}
TEST_CHALLENGE_GROUPS: Dict[str, str] = {
    "40097996": "vikesh-cement2026",
    "40059289": "vikesh-cement2026",
    "34668592": "sandworkers-dhaka",
}

REJECTED_CANDIDATES: Dict[str, str] = {
    "40059290": "near-duplicate",
    "21832854": "brickproductioncontext",
    "30571028": "brickproductioncontext",
    "9762080": "brickproductioncontext",
    "35837136": "unclearsite",
    "11091154": "tinyambiguousbackgroundheads",
    "36096131": "mixedhelmets/ambiguousheads",
    "12243529": "villageunclearconstruction",
    "12327262": "backgroundheadwearunknown",
    "37556467": "factoryunclearconstruction",
    "14470702": "headfullyhiddenhelmetunknown (never fabricate negative label for fully hidden unknown helmet)",
}


# ---------------------------------------------------------------------------
# Utility & Validation Helpers
# ---------------------------------------------------------------------------
def compute_sha256(target: Path | bytes) -> str:
    h = hashlib.sha256()
    if isinstance(target, Path):
        with open(target, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
    else:
        h.update(target)
    return h.hexdigest()


def phash_distance(h1: int | str, h2: int | str) -> int:
    val1 = int(h1, 16) if isinstance(h1, str) else int(h1)
    val2 = int(h2, 16) if isinstance(h2, str) else int(h2)
    return (val1 ^ val2).bit_count()


def xywh_to_yolo_line(cls_id: int, bbox: List[int], w_img: float, h_img: float) -> str:
    x, y, w, h = bbox
    xc = (x + w / 2.0) / w_img
    yc = (y + h / 2.0) / h_img
    nw = w / w_img
    nh = h / h_img
    return f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n"


def validate_image_file(img_p: Path) -> Tuple[int, int]:
    """Open and fully decode image to verify integrity and return dimensions."""
    try:
        with Image.open(img_p) as img:
            img.load()
            w, h = img.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid dimensions {w}x{h} for {img_p}")
            return w, h
    except Exception as err:
        raise ValueError(f"Failed to open/verify image {img_p}: {err}") from err


def validate_yolo_label_file(
    lbl_p: Path,
    img_w: int,
    img_h: int,
    tol: float = 1e-5,
) -> List[Tuple[int, float, float, float, float]]:
    """
    Validate YOLO format annotations strictly:
    5 values per line, integer class 0 or 1, finite numbers, positive w/h,
    and centers & edges within [0, 1] within numeric tolerance tol.
    """
    if not lbl_p.exists():
        raise FileNotFoundError(f"Missing label file: {lbl_p}")

    lines = lbl_p.read_text(encoding="utf-8").strip().splitlines()
    parsed_boxes: List[Tuple[int, float, float, float, float]] = []

    for line_idx, line in enumerate(lines, 1):
        line_clean = line.strip()
        if not line_clean:
            continue
        parts = line_clean.split()
        if len(parts) != 5:
            raise ValueError(
                f"Malformed YOLO line {line_idx} in {lbl_p}: expected 5 values, got {len(parts)} ('{line}')"
            )

        cls_str, xc_str, yc_str, w_str, h_str = parts
        if cls_str not in ("0", "1"):
            raise ValueError(
                f"Invalid class '{cls_str}' on line {line_idx} in {lbl_p}: must be exact integer 0 or 1"
            )

        try:
            xc = float(xc_str)
            yc = float(yc_str)
            w = float(w_str)
            h = float(h_str)
        except ValueError as err:
            raise ValueError(f"Non-numeric coordinate on line {line_idx} in {lbl_p}: {err}") from err

        if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(w) and math.isfinite(h)):
            raise ValueError(f"Non-finite coordinates on line {line_idx} in {lbl_p}: {parts}")

        if w <= 0.0 or h <= 0.0:
            raise ValueError(
                f"Non-positive box dimension (w={w}, h={h}) on line {line_idx} in {lbl_p}"
            )

        if xc < -tol or xc > 1.0 + tol or yc < -tol or yc > 1.0 + tol:
            raise ValueError(
                f"Box center out of bounds (xc={xc}, yc={yc}) on line {line_idx} in {lbl_p} (tol={tol})"
            )

        x_min = xc - w / 2.0
        x_max = xc + w / 2.0
        y_min = yc - h / 2.0
        y_max = yc + h / 2.0

        if x_min < -tol or y_min < -tol or x_max > 1.0 + tol or y_max > 1.0 + tol:
            raise ValueError(
                f"Box edges out of bounds [x_min={x_min:.6f}, y_min={y_min:.6f}, "
                f"x_max={x_max:.6f}, y_max={y_max:.6f}] on line {line_idx} in {lbl_p} (tol={tol})"
            )

        if w > 1.0 + tol or h > 1.0 + tol:
            raise ValueError(
                f"Box dimension exceeds 1.0 (w={w}, h={h}) on line {line_idx} in {lbl_p} (tol={tol})"
            )

        parsed_boxes.append((int(cls_str), xc, yc, w, h))

    return parsed_boxes


def compute_coverage_stats(covs: List[float]) -> Dict[str, float]:
    if not covs:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0}
    s = sorted(covs)
    return {
        "min": round(min(s), 4),
        "max": round(max(s), 4),
        "mean": round(sum(s) / len(s), 4),
        "median": round(s[len(s) // 2], 4),
    }


# ---------------------------------------------------------------------------
# Core Builder Implementation
# ---------------------------------------------------------------------------
def main() -> None:
    print("=== Building SHWD Construction Occlusion v3 Dataset ===")

    # -----------------------------------------------------------------------
    # Step 0: Pre-flight Integrity & Input Dependency Checks
    # Fail BEFORE creating any output directories if inputs are missing/corrupted.
    # -----------------------------------------------------------------------
    if OUT_DIR.exists():
        raise FileExistsError(
            f"Refusing execution: destination {OUT_DIR} already exists. "
            "Safe failure prohibits subsequent overwrites to protect audit integrity."
        )
    if DOCS_CHALLENGE_DIR.exists():
        raise FileExistsError(
            f"Refusing execution: destination challenge directory {DOCS_CHALLENGE_DIR} already exists."
        )

    required_inputs = [
        (V2_DIR, "v2 base directory"),
        (V2_DIR / "source-manifest.json", "v2 source manifest"),
        (FINGERPRINTS_PATH, "fingerprints JSON"),
        (SUPPLEMENT_MANIFEST_PATH, "supplement manifest JSON"),
        (CANDIDATES_PATH, "candidates JSON"),
        (USER_REGRESSION_PATH, "user regression image"),
    ]
    for p, desc in required_inputs:
        if not p.exists():
            raise FileNotFoundError(f"Required input does not exist: {desc} at {p}")

    # Require actual 7542 base fingerprints
    fp_json = json.loads(FINGERPRINTS_PATH.read_text(encoding="utf-8"))
    fp_entries = fp_json.get("images", [])
    if len(fp_entries) != 7542:
        raise ValueError(
            f"Integrity failure: expected exactly 7542 base fingerprints in {FINGERPRINTS_PATH}, "
            f"found {len(fp_entries)}."
        )

    # Require actual 70 supplement rows
    supplement_rows: List[Dict[str, Any]] = json.loads(
        SUPPLEMENT_MANIFEST_PATH.read_text(encoding="utf-8")
    )
    if len(supplement_rows) != 70:
        raise ValueError(
            f"Integrity failure: expected exactly 70 supplement rows in {SUPPLEMENT_MANIFEST_PATH}, "
            f"found {len(supplement_rows)}."
        )

    # Require actual 19 candidate entries and check files on disk
    candidates_raw: List[Dict[str, Any]] = json.loads(
        CANDIDATES_PATH.read_text(encoding="utf-8")
    )
    if len(candidates_raw) != 19:
        raise ValueError(
            f"Integrity failure: expected exactly 19 candidates in {CANDIDATES_PATH}, "
            f"found {len(candidates_raw)}."
        )

    for cand in candidates_raw:
        cand_p = Path(cand.get("image", ""))
        if not cand_p.is_absolute():
            cand_p = REPO_ROOT / cand_p
        if not cand_p.exists():
            cand_p = CANDIDATES_PATH.parent / cand_p.name
        if not cand_p.exists():
            cand_p = CANDIDATES_PATH.parent / "images" / cand_p.name
        if not cand_p.exists():
            raise FileNotFoundError(
                f"Candidate image not found on disk: {cand.get('image')} (cand id {cand.get('id')})"
            )

    # Check user regression hash before proceeding
    user_reg_sha = compute_sha256(USER_REGRESSION_PATH)
    if user_reg_sha != USER_REGRESSION_SHA:
        raise ValueError(
            f"User regression SHA mismatch: {user_reg_sha} != {USER_REGRESSION_SHA}"
        )

    # Check v2 manifest count
    v2_manifest: List[Dict[str, Any]] = json.loads(
        (V2_DIR / "source-manifest.json").read_text(encoding="utf-8")
    )
    if len(v2_manifest) != (4893 + 1205 + 1514):
        raise ValueError(
            f"Unexpected source v2 manifest entry count: {len(v2_manifest)} (expected 7612)"
        )

    # Pre-flight passed: Initialize output directories
    # Note: Challenge files are physically placed under DOCS_CHALLENGE_DIR.
    # OUT_DIR/challenge is NOT created.
    for split in ("train", "val", "test"):
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=False)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=False)
    (DOCS_CHALLENGE_DIR / "images").mkdir(parents=True, exist_ok=False)
    (DOCS_CHALLENGE_DIR / "labels").mkdir(parents=True, exist_ok=False)

    # -----------------------------------------------------------------------
    # Step 1: Copy physically and verify base v2 dataset
    # -----------------------------------------------------------------------
    print("\n[Step 1] Copying and verifying shwd_construction_v2 base...")
    v2_manifest_path = V2_DIR / "source-manifest.json"
    shutil.copy2(v2_manifest_path, OUT_DIR / "base-source-manifest.json")

    v2_split_counts = {"train": 0, "val": 0, "test": 0}
    for row in v2_manifest:
        split = row["split"]
        img_rel = row["image"]
        lbl_rel = row["label"]
        v2_split_counts[split] = v2_split_counts.get(split, 0) + 1

        src_img = V2_DIR / img_rel
        dest_img = OUT_DIR / img_rel
        src_lbl = V2_DIR / lbl_rel
        dest_lbl = OUT_DIR / lbl_rel

        # Verify source hashes
        src_img_sha = compute_sha256(src_img)
        if src_img_sha != row["image_sha256"]:
            raise ValueError(f"Source image SHA mismatch for {src_img}: {src_img_sha} != {row['image_sha256']}")
        src_lbl_sha = compute_sha256(src_lbl)
        if src_lbl_sha != row["label_sha256"]:
            raise ValueError(f"Source label SHA mismatch for {src_lbl}: {src_lbl_sha} != {row['label_sha256']}")

        # Physical copy
        shutil.copy2(src_img, dest_img)
        shutil.copy2(src_lbl, dest_lbl)

        # Verify copied destination hashes
        dest_img_sha = compute_sha256(dest_img)
        if dest_img_sha != row["image_sha256"]:
            raise ValueError(f"Copied image SHA mismatch for {dest_img}")
        dest_lbl_sha = compute_sha256(dest_lbl)
        if dest_lbl_sha != row["label_sha256"]:
            raise ValueError(f"Copied label SHA mismatch for {dest_lbl}")

    print(f"Base v2 copied and verified: train={v2_split_counts['train']}, val={v2_split_counts['val']}, test={v2_split_counts['test']}")
    if (v2_split_counts["train"], v2_split_counts["val"], v2_split_counts["test"]) != (4893, 1205, 1514):
        raise ValueError(f"Unexpected source v2 split counts: {v2_split_counts}")

    # -----------------------------------------------------------------------
    # Step 2: Build fingerprint pool for deduplication
    # -----------------------------------------------------------------------
    print("\n[Step 2] Building fingerprint pool from curation fingerprints and 70-supplement...")
    pool_shas: Set[str] = set()
    pool_phashes: List[Tuple[str, int]] = []

    for entry in fp_entries:
        if "sha256" in entry:
            pool_shas.add(entry["sha256"])
        if entry.get("phash") is not None:
            pool_phashes.append((
                entry.get("path", "curation_image"),
                int(str(entry["phash"]), 16) if isinstance(entry["phash"], str) else int(entry["phash"])
            ))

    shutil.copy2(SUPPLEMENT_MANIFEST_PATH, OUT_DIR / "supplement-provenance.json")
    shutil.copy2(SUPPLEMENT_MANIFEST_PATH, OUT_DIR / "70supplementprovenance.json")
    for row in supplement_rows:
        if "sha256" in row:
            pool_shas.add(row["sha256"])
        if row.get("phash") is not None:
            pool_phashes.append((
                row.get("path", str(row.get("id", "supp_image"))),
                int(str(row["phash"]), 16) if isinstance(row["phash"], str) else int(row["phash"])
            ))

    # User regression SHA is strictly forbidden in training
    pool_shas.add(USER_REGRESSION_SHA)
    print(f"Initial deduplication pool: {len(pool_shas)} SHAs, {len(pool_phashes)} pHashes.")

    # -----------------------------------------------------------------------
    # Step 3: Generate Training Synthetic Overlays from Eligible Supplement Rows
    # Use manifest boxes for eligibility check against actual image dimensions.
    # Canonical bounding boxes for rendering are read directly from parent YOLO label bytes.
    # Labels are preserved byte-for-byte identical.
    # -----------------------------------------------------------------------
    print("\n[Step 3] Processing supplement rows for synthetic training overlays...")
    eligible_supplement_rows: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for row in supplement_rows:
        labels = row.get("labels", [])
        if not labels or not all(l.get("class") == 1 for l in labels):
            continue

        manifest_largest = max(labels, key=lambda l: l["bbox"][2] * l["bbox"][3])
        mx, my, mw, mh = manifest_largest["bbox"]

        # Resolve parent image path to validate actual image dimensions
        parent_id = str(row["id"])
        parent_stem = parent_id if parent_id.startswith("sh17_") else f"sh17_{parent_id}"
        cand_img_paths = [
            Path(row.get("path", "")),
            OUT_DIR / "images" / "train" / f"{parent_stem}.jpg",
            V2_DIR / "images" / "train" / f"{parent_stem}.jpg",
        ]
        resolved_parent_img = None
        for cp in cand_img_paths:
            if cp.exists():
                resolved_parent_img = cp
                break
        if not resolved_parent_img:
            continue

        img_w, img_h = validate_image_file(resolved_parent_img)
        # Margin check using actual image dimensions rather than hardcoded 628
        if min(mw, mh) >= 28 and mx >= 12 and my >= 12 and (mx + mw) <= (img_w - 12) and (my + mh) <= (img_h - 12):
            eligible_supplement_rows.append((row, manifest_largest))

    eligible_supplement_rows.sort(key=lambda t: str(t[0].get("id", "")))
    print(f"Eligible supplement negative rows found: {len(eligible_supplement_rows)}")

    provenance_entries: List[Dict[str, Any]] = []
    train_coverages: List[float] = []
    train_type_accepted: Dict[str, int] = {t: 0 for t in TYPES}
    train_type_rejected: Dict[str, int] = {t: 0 for t in TYPES}
    train_synthetic_count = 0

    for p_idx, (row, manifest_largest) in enumerate(eligible_supplement_rows):
        parent_id = str(row["id"])
        parent_stem = parent_id if parent_id.startswith("sh17_") else f"sh17_{parent_id}"
        parent_img_path = OUT_DIR / "images" / "train" / f"{parent_stem}.jpg"
        if not parent_img_path.exists():
            parent_img_path = V2_DIR / "images" / "train" / f"{parent_stem}.jpg"
        if not parent_img_path.exists():
            parent_img_path = Path(row.get("path", ""))
        if not parent_img_path.exists():
            raise FileNotFoundError(f"Missing parent image: {parent_stem}")

        parent_img = Image.open(parent_img_path).convert("RGB")
        img_w, img_h = parent_img.size

        parent_lbl_path = OUT_DIR / "labels" / "train" / f"{parent_stem}.txt"
        if not parent_lbl_path.exists():
            parent_lbl_path = V2_DIR / "labels" / "train" / f"{parent_stem}.txt"
        if not parent_lbl_path.exists():
            raise FileNotFoundError(f"Missing parent label: {parent_stem}")

        parent_label_bytes = parent_lbl_path.read_bytes()
        # Parse canonical boxes from parent label bytes using actual image dimensions
        yolo_boxes = validate_yolo_label_file(parent_lbl_path, img_w, img_h)
        if not yolo_boxes:
            raise ValueError(f"Parent label has no annotations: {parent_lbl_path}")
        if any(cls_id != 1 for cls_id, _, _, _, _ in yolo_boxes):
            raise ValueError(f"Parent label contains non-class-1 box: {parent_lbl_path}")

        canonical_boxes: List[List[int]] = []
        for cls_id, xc, yc, nw, nh in yolo_boxes:
            bx = int(round((xc - nw / 2.0) * img_w))
            by = int(round((yc - nh / 2.0) * img_h))
            bw = int(round(nw * img_w))
            bh = int(round(nh * img_h))
            canonical_boxes.append([bx, by, bw, bh])

        largest_box = max(canonical_boxes, key=lambda b: b[2] * b[3])
        other_boxes = [b for b in canonical_boxes if b is not largest_box]

        for t_idx, obj_type in enumerate(TYPES):
            for var_idx in (0, 1):
                stable_idx = p_idx * len(TYPES) * 2 + t_idx * 2 + var_idx
                seed = 1000 + stable_idx

                res = render_occlusion(
                    image=parent_img,
                    bbox=largest_box,
                    other_boxes=other_boxes,
                    object_type=obj_type,
                    seed=seed,
                    heldout=False,
                )
                if res is None:
                    train_type_rejected[obj_type] += 1
                    continue

                rendered_img, meta = res
                stem = f"occ_{parent_stem}_{obj_type}_{var_idx}"
                dest_img_path = OUT_DIR / "images" / "train" / f"{stem}.jpg"
                dest_lbl_path = OUT_DIR / "labels" / "train" / f"{stem}.txt"

                rendered_img.save(dest_img_path, format="JPEG", quality=95)
                # Keep labels byte-for-byte identical to parent
                dest_lbl_path.write_bytes(parent_label_bytes)

                coverage = float(meta.get("head_coverage", 0.0))
                train_coverages.append(coverage)
                train_type_accepted[obj_type] += 1
                train_synthetic_count += 1

                img_sha = compute_sha256(dest_img_path)
                provenance_entries.append({
                    "id": stem,
                    "split": "train",
                    "image": f"images/train/{stem}.jpg",
                    "label": f"labels/train/{stem}.txt",
                    "parent_id": parent_id,
                    "source_group": row.get("group"),
                    "license": row.get("license"),
                    "geometry_seed": seed,
                    "object_type": obj_type,
                    "coverage": coverage,
                    "other_head_max_coverage": meta.get("other_head_max_coverage"),
                    "synthetic": True,
                    "labels_unchanged": True,
                    "sha256": img_sha,
                })

    print(f"Generated {train_synthetic_count} training synthetic overlays.")

    # -----------------------------------------------------------------------
    # Step 4: Process 19 Real Occlusion Candidates
    # Retain actual review statuses, reasons, source_page, and download_url.
    # Challenge candidates are physically placed under DOCS_CHALLENGE_DIR.
    # -----------------------------------------------------------------------
    print("\n[Step 4] Auditing and processing 19 real occlusion candidates...")
    real_review_entries: List[Dict[str, Any]] = []
    challenge_cases: List[Dict[str, Any]] = []
    accepted_train_reals: List[str] = []
    accepted_test_reals: List[str] = []

    for cand in candidates_raw:
        cand_id_str = str(cand.get("id", ""))
        num_id = re.sub(r"[^0-9]", "", cand_id_str)
        cand_path = Path(cand.get("image", ""))
        if not cand_path.is_absolute():
            cand_path = REPO_ROOT / cand_path
        if not cand_path.exists():
            cand_path = CANDIDATES_PATH.parent / cand_path.name
        if not cand_path.exists():
            cand_path = CANDIDATES_PATH.parent / "images" / cand_path.name

        license_str = cand.get("license") or "Pexels License"
        source_page_str = cand.get("source_page") or cand.get("url") or ""
        download_url_str = cand.get("download_url") or cand.get("url") or ""

        # Check explicit rejected list
        if num_id in REJECTED_CANDIDATES:
            real_review_entries.append({
                "id": f"pexels_{num_id}",
                "candidate_id": num_id,
                "status": "rejected",
                "target_split": None,
                "group": None,
                "labels": [],
                "source_page": source_page_str,
                "download_url": download_url_str,
                "url": source_page_str or download_url_str,
                "license": license_str,
                "review_method": "AI review no independent human",
                "reason": REJECTED_CANDIDATES[num_id],
            })
            continue

        if not cand_path.exists():
            real_review_entries.append({
                "id": f"pexels_{num_id}",
                "candidate_id": num_id,
                "status": "rejected",
                "target_split": None,
                "group": None,
                "labels": [],
                "source_page": source_page_str,
                "download_url": download_url_str,
                "url": source_page_str or download_url_str,
                "license": license_str,
                "review_method": "AI review no independent human",
                "reason": f"File not found on disk: {cand_path}",
            })
            continue

        # Signature & Deduplication check
        cand_sig = signature(cand_path)
        c_sha = cand_sig["sha256"]
        c_phash = int(str(cand_sig["phash"]), 16) if isinstance(cand_sig["phash"], str) else int(cand_sig["phash"])

        is_dup = False
        dup_reason = ""
        if c_sha in pool_shas:
            is_dup = True
            dup_reason = "exact sha256 match with existing dataset pool"
        else:
            for p_name, p_val in pool_phashes:
                if phash_distance(c_phash, p_val) <= 8:
                    is_dup = True
                    dup_reason = f"pHash distance <= 8 against {p_name}"
                    break

        if is_dup:
            real_review_entries.append({
                "id": f"pexels_{num_id}",
                "candidate_id": num_id,
                "status": "rejected_overlap",
                "target_split": None,
                "group": None,
                "labels": [],
                "source_page": source_page_str,
                "download_url": download_url_str,
                "url": source_page_str or download_url_str,
                "license": license_str,
                "review_method": "AI review no independent human",
                "reason": dup_reason,
            })
            continue

        pool_shas.add(c_sha)
        pool_phashes.append((str(cand_path), c_phash))

        # Accept Train (5)
        if num_id in TRAIN_REAL_CANDIDATES:
            accepted_train_reals.append(num_id)
            boxes = TRAIN_REAL_CANDIDATES[num_id]
            dest_img = OUT_DIR / "images" / "train" / f"pexels_{num_id}.jpg"
            dest_lbl = OUT_DIR / "labels" / "train" / f"pexels_{num_id}.txt"

            shutil.copy2(cand_path, dest_img)
            dest_img_sha = compute_sha256(dest_img)
            if dest_img_sha != c_sha:
                raise ValueError(f"Copied real image SHA mismatch for {dest_img}")

            cand_w, cand_h = validate_image_file(dest_img)
            lbl_content = "".join(xywh_to_yolo_line(1, b, cand_w, cand_h) for b in boxes)
            dest_lbl.write_text(lbl_content, encoding="utf-8")

            real_review_entries.append({
                "id": f"pexels_{num_id}",
                "candidate_id": num_id,
                "status": "accepted",
                "target_split": "train",
                "group": TRAIN_REAL_GROUP,
                "labels": boxes,
                "source_page": source_page_str,
                "download_url": download_url_str,
                "url": source_page_str or download_url_str,
                "license": license_str,
                "review_method": "AI review no independent human",
                "reason": "reviewed manual AI label, unhelmeted head(s) in construction scene",
            })

            provenance_entries.append({
                "id": f"pexels_{num_id}",
                "split": "train",
                "image": f"images/train/pexels_{num_id}.jpg",
                "label": f"labels/train/pexels_{num_id}.txt",
                "parent_id": None,
                "source_group": TRAIN_REAL_GROUP,
                "license": license_str,
                "source_page": source_page_str,
                "download_url": download_url_str,
                "geometry_seed": None,
                "object_type": None,
                "coverage": None,
                "other_head_max_coverage": None,
                "synthetic": False,
                "labels_unchanged": True,
                "sha256": c_sha,
            })

        # Accept Test Challenge (3) - physically placed under DOCS_CHALLENGE_DIR
        elif num_id in TEST_CHALLENGE_CANDIDATES:
            accepted_test_reals.append(num_id)
            boxes = TEST_CHALLENGE_CANDIDATES[num_id]
            dest_img = DOCS_CHALLENGE_DIR / "images" / f"pexels_{num_id}.jpg"
            dest_lbl = DOCS_CHALLENGE_DIR / "labels" / f"pexels_{num_id}.txt"

            shutil.copy2(cand_path, dest_img)
            dest_img_sha = compute_sha256(dest_img)
            if dest_img_sha != c_sha:
                raise ValueError(f"Copied challenge real image SHA mismatch for {dest_img}")

            cand_w, cand_h = validate_image_file(dest_img)
            lbl_content = "".join(xywh_to_yolo_line(1, b, cand_w, cand_h) for b in boxes)
            dest_lbl.write_text(lbl_content, encoding="utf-8")

            group_name = TEST_CHALLENGE_GROUPS[num_id]
            real_review_entries.append({
                "id": f"pexels_{num_id}",
                "candidate_id": num_id,
                "status": "heldout",
                "target_split": "test",
                "group": group_name,
                "labels": boxes,
                "source_page": source_page_str,
                "download_url": download_url_str,
                "url": source_page_str or download_url_str,
                "license": license_str,
                "review_method": "AI review no independent human",
                "reason": "heldout test challenge candidate outside standard splits",
            })

            challenge_cases.append({
                "id": f"pexels_{num_id}",
                "image": str(dest_img.resolve()),
                "labels": str(dest_lbl.resolve()),
                "expected_hat_count": 0,
                "group": group_name,
                "kind": "real_construction",
                "split": "test",
                "object_type": None,
            })

            provenance_entries.append({
                "id": f"pexels_{num_id}",
                "split": "test",
                "image": str(dest_img.resolve()),
                "label": str(dest_lbl.resolve()),
                "parent_id": None,
                "source_group": group_name,
                "license": license_str,
                "source_page": source_page_str,
                "download_url": download_url_str,
                "geometry_seed": None,
                "object_type": None,
                "coverage": None,
                "other_head_max_coverage": None,
                "synthetic": False,
                "labels_unchanged": True,
                "sha256": c_sha,
            })

    print(f"Reviewed candidates: train={len(accepted_train_reals)}, test_challenge={len(accepted_test_reals)}, total={len(real_review_entries)}")
    if len(real_review_entries) != 19:
        raise ValueError(f"Integrity check failed: expected 19 review entries, got {len(real_review_entries)}")

    # -----------------------------------------------------------------------
    # Step 5: Heldout Challenge Synthetic Overlays (for 40097996 & 34668592)
    # Stored physically under DOCS_CHALLENGE_DIR.
    # -----------------------------------------------------------------------
    print("\n[Step 5] Generating heldout synthetic challenge variants in DOCS_CHALLENGE_DIR...")
    challenge_synthetic_count = 0
    challenge_coverages: List[float] = []
    challenge_type_accepted: Dict[str, int] = {t: 0 for t in TYPES}
    challenge_type_rejected: Dict[str, int] = {t: 0 for t in TYPES}

    for ch_idx, target_id in enumerate(["40097996", "34668592"]):
        if target_id not in accepted_test_reals:
            continue

        parent_img_path = DOCS_CHALLENGE_DIR / "images" / f"pexels_{target_id}.jpg"
        parent_lbl_path = DOCS_CHALLENGE_DIR / "labels" / f"pexels_{target_id}.txt"
        parent_img = Image.open(parent_img_path).convert("RGB")
        img_w, img_h = parent_img.size

        parent_label_bytes = parent_lbl_path.read_bytes()
        # Parse canonical boxes from parent label bytes
        yolo_boxes = validate_yolo_label_file(parent_lbl_path, img_w, img_h)
        if not yolo_boxes:
            raise ValueError(f"Challenge parent label has no annotations: {parent_lbl_path}")
        if any(cls_id != 1 for cls_id, _, _, _, _ in yolo_boxes):
            raise ValueError(f"Challenge parent label contains non-class-1 box: {parent_lbl_path}")

        canonical_boxes: List[List[int]] = []
        for cls_id, xc, yc, nw, nh in yolo_boxes:
            bx = int(round((xc - nw / 2.0) * img_w))
            by = int(round((yc - nh / 2.0) * img_h))
            bw = int(round(nw * img_w))
            bh = int(round(nh * img_h))
            canonical_boxes.append([bx, by, bw, bh])

        largest_head = max(canonical_boxes, key=lambda b: b[2] * b[3])
        other_boxes = [b for b in canonical_boxes if b is not largest_head]
        ch_group = TEST_CHALLENGE_GROUPS[target_id]

        for t_idx, obj_type in enumerate(TYPES):
            seed = 9000 + ch_idx * len(TYPES) + t_idx
            res = render_occlusion(
                image=parent_img,
                bbox=largest_head,
                other_boxes=other_boxes,
                object_type=obj_type,
                seed=seed,
                heldout=True,
            )
            if res is None:
                challenge_type_rejected[obj_type] += 1
                continue

            rendered_img, meta = res
            stem = f"occ_challenge_{target_id}_{obj_type}"
            c_img_path = DOCS_CHALLENGE_DIR / "images" / f"{stem}.jpg"
            c_lbl_path = DOCS_CHALLENGE_DIR / "labels" / f"{stem}.txt"

            rendered_img.save(c_img_path, format="JPEG", quality=95)
            c_lbl_path.write_bytes(parent_label_bytes)

            challenge_synthetic_count += 1
            challenge_type_accepted[obj_type] += 1
            cov = float(meta.get("head_coverage", 0.0))
            challenge_coverages.append(cov)

            challenge_cases.append({
                "id": stem,
                "image": str(c_img_path.resolve()),
                "labels": str(c_lbl_path.resolve()),
                "expected_hat_count": 0,
                "group": ch_group,
                "kind": "synthetic_construction",
                "split": "test",
                "object_type": obj_type,
            })

            provenance_entries.append({
                "id": stem,
                "split": "test",
                "image": str(c_img_path.resolve()),
                "label": str(c_lbl_path.resolve()),
                "parent_id": f"pexels_{target_id}",
                "source_group": ch_group,
                "license": "Pexels License",
                "geometry_seed": seed,
                "object_type": obj_type,
                "coverage": cov,
                "other_head_max_coverage": meta.get("other_head_max_coverage"),
                "synthetic": True,
                "labels_unchanged": True,
                "sha256": compute_sha256(c_img_path),
            })

    print(f"Generated {challenge_synthetic_count} heldout challenge synthetic variants.")

    # -----------------------------------------------------------------------
    # Step 6: Known User Regression Test Challenge Case
    # Stored under DOCS_CHALLENGE_DIR.
    # -----------------------------------------------------------------------
    print("\n[Step 6] Adding known user regression test case...")
    dest_user_img = DOCS_CHALLENGE_DIR / "images" / "camera-crop.png"
    shutil.copy2(USER_REGRESSION_PATH, dest_user_img)

    challenge_cases.append({
        "id": "camera_crop",
        "image": str(dest_user_img.resolve()),
        "labels": None,
        "expected_hat_count": 0,
        "group": "user_regression",
        "kind": "known_user_regression",
        "split": "test",
        "object_type": None,
    })

    provenance_entries.append({
        "id": "camera_crop",
        "split": "test",
        "image": str(dest_user_img.resolve()),
        "label": None,
        "parent_id": None,
        "source_group": "user_regression",
        "license": "Proprietary regression asset",
        "geometry_seed": None,
        "object_type": None,
        "coverage": None,
        "other_head_max_coverage": None,
        "synthetic": False,
        "labels_unchanged": True,
        "sha256": USER_REGRESSION_SHA,
    })

    # Save challenge manifests at canonical DOCS_CHALLENGE_DIR/cases.json
    cases_manifest_str = json.dumps(challenge_cases, indent=2)
    (DOCS_CHALLENGE_DIR / "cases.json").write_text(cases_manifest_str, encoding="utf-8")
    (OUT_DIR / "challenge-cases.json").write_text(cases_manifest_str, encoding="utf-8")

    # -----------------------------------------------------------------------
    # Step 7: Write data.yaml with json.dumps quoted root
    # Challenge suite remains strictly outside data.yaml.
    # -----------------------------------------------------------------------
    print("\n[Step 7] Writing data.yaml...")
    abs_root_quoted = json.dumps(str(OUT_DIR.resolve()))
    data_yaml_text = (
        f"path: {abs_root_quoted}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"names:\n"
        f"  0: hat\n"
        f"  1: person\n"
    )
    (OUT_DIR / "data.yaml").write_text(data_yaml_text, encoding="utf-8")

    # -----------------------------------------------------------------------
    # Step 8: Exhaustive Validation & Quality Counts
    # -----------------------------------------------------------------------
    print("\n[Step 8] Validating all images, labels, and bounding boxes...")
    split_img_counts = {}
    split_lbl_counts = {}
    class_box_counts = {"train": {0: 0, 1: 0}, "val": {0: 0, 1: 0}, "test": {0: 0, 1: 0}}
    total_boxes = 0
    train_image_shas: Set[str] = set()

    for s in ("train", "val", "test"):
        img_dir = OUT_DIR / "images" / s
        lbl_dir = OUT_DIR / "labels" / s

        imgs = sorted([p for p in img_dir.iterdir() if p.is_file()])
        lbls = sorted([p for p in lbl_dir.iterdir() if p.is_file()])

        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}

        if img_stems != lbl_stems:
            missing_lbls = sorted(list(img_stems - lbl_stems))
            extra_lbls = sorted(list(lbl_stems - img_stems))
            raise ValueError(
                f"Split {s} stem mismatch: missing labels {missing_lbls[:5]}, extra labels {extra_lbls[:5]}"
            )

        split_img_counts[s] = len(imgs)
        split_lbl_counts[s] = len(lbls)

        for img_p in imgs:
            w_img, h_img = validate_image_file(img_p)
            if s == "train":
                train_image_shas.add(compute_sha256(img_p))

            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            parsed_boxes = validate_yolo_label_file(lbl_p, w_img, h_img, tol=1e-5)
            for cls_val, _, _, _, _ in parsed_boxes:
                class_box_counts[s][cls_val] += 1
                total_boxes += 1

    # Validate challenge files: images and labels stem check (except regression without label)
    ch_img_paths = sorted([p for p in (DOCS_CHALLENGE_DIR / "images").iterdir() if p.is_file()])
    ch_lbl_paths = sorted([p for p in (DOCS_CHALLENGE_DIR / "labels").iterdir() if p.is_file()])
    ch_img_stems = {p.stem for p in ch_img_paths}
    ch_lbl_stems = {p.stem for p in ch_lbl_paths}

    expected_ch_lbl_stems = ch_img_stems - {"camera-crop"}
    if ch_lbl_stems != expected_ch_lbl_stems:
        missing_ch = sorted(list(expected_ch_lbl_stems - ch_lbl_stems))
        extra_ch = sorted(list(ch_lbl_stems - expected_ch_lbl_stems))
        raise ValueError(
            f"Challenge stem mismatch: missing labels {missing_ch}, extra labels {extra_ch}"
        )

    ch_box_counts = {0: 0, 1: 0}
    challenge_image_shas: Dict[str, Path] = {}
    for ch_img in ch_img_paths:
        w_img, h_img = validate_image_file(ch_img)
        ch_sha = compute_sha256(ch_img)
        challenge_image_shas[ch_sha] = ch_img

        if ch_img.stem != "camera-crop":
            ch_lbl = DOCS_CHALLENGE_DIR / "labels" / f"{ch_img.stem}.txt"
            parsed_boxes = validate_yolo_label_file(ch_lbl, w_img, h_img, tol=1e-5)
            for cls_val, _, _, _, _ in parsed_boxes:
                ch_box_counts[cls_val] += 1
                total_boxes += 1

    # Security check: ALL challenge (real, synthetic, regression) SHAs absent from train
    leakage = set(challenge_image_shas.keys()) & train_image_shas
    if leakage:
        leaked_files = [str(challenge_image_shas[s]) for s in leakage]
        raise ValueError(f"CRITICAL: Challenge image SHA detected in training set: {leaked_files}")
    if USER_REGRESSION_SHA in train_image_shas:
        raise ValueError("CRITICAL: User regression image SHA detected in training set!")

    # Verify train and challenge groups are strictly disjoint
    train_groups = {
        e["source_group"] for e in provenance_entries
        if e["split"] == "train" and e.get("source_group")
    }
    challenge_groups = {
        e["source_group"] for e in provenance_entries
        if e["split"] == "test" and e.get("source_group")
    }
    for c in challenge_cases:
        if c.get("group"):
            challenge_groups.add(c["group"])

    group_leakage = train_groups & challenge_groups
    if group_leakage:
        raise ValueError(f"Train and challenge groups overlap: {group_leakage}")

    # Verify source-newreal and destination SHA equality
    for rev in real_review_entries:
        if rev["status"] in ("accepted", "heldout"):
            num_id = rev["candidate_id"]
            for cand in candidates_raw:
                if re.sub(r"[^0-9]", "", str(cand.get("id", ""))) == num_id:
                    c_path = Path(cand.get("image", ""))
                    if not c_path.is_absolute():
                        c_path = REPO_ROOT / c_path
                    if not c_path.exists():
                        c_path = CANDIDATES_PATH.parent / c_path.name
                    if not c_path.exists():
                        c_path = CANDIDATES_PATH.parent / "images" / c_path.name

                    if rev["status"] == "accepted":
                        d_path = OUT_DIR / "images" / "train" / f"pexels_{num_id}.jpg"
                    else:
                        d_path = DOCS_CHALLENGE_DIR / "images" / f"pexels_{num_id}.jpg"

                    if compute_sha256(c_path) != compute_sha256(d_path):
                        raise ValueError(f"New real SHA inequality: {c_path} vs {d_path}")
                    break

    # Original test/val filenames, counts, and label bytes must match v2 exactly
    for split in ("val", "test"):
        v2_imgs = sorted([p.name for p in (V2_DIR / "images" / split).iterdir() if p.is_file()])
        v3_imgs = sorted([p.name for p in (OUT_DIR / "images" / split).iterdir() if p.is_file()])
        if v2_imgs != v3_imgs:
            raise ValueError(f"v3 {split} image filenames do not match v2: {len(v2_imgs)} vs {len(v3_imgs)}")

        v2_lbls = sorted([p.name for p in (V2_DIR / "labels" / split).iterdir() if p.is_file()])
        v3_lbls = sorted([p.name for p in (OUT_DIR / "labels" / split).iterdir() if p.is_file()])
        if v2_lbls != v3_lbls:
            raise ValueError(f"v3 {split} label filenames do not match v2: {len(v2_lbls)} vs {len(v3_lbls)}")

        for fname in v2_lbls:
            v2_bytes = (V2_DIR / "labels" / split / fname).read_bytes()
            v3_bytes = (OUT_DIR / "labels" / split / fname).read_bytes()
            if v2_bytes != v3_bytes:
                raise ValueError(f"Label byte mismatch between v2 and v3 for {split}/{fname}")

    # Recheck source v2 manifest hashes after export before marking original_sha_unchanged PASS
    for row in v2_manifest:
        dest_img = OUT_DIR / row["image"]
        dest_lbl = OUT_DIR / row["label"]
        src_img = V2_DIR / row["image"]
        src_lbl = V2_DIR / row["label"]

        dest_img_sha = compute_sha256(dest_img)
        if dest_img_sha != row["image_sha256"]:
            raise ValueError(f"Destination image hash altered: {dest_img}")
        dest_lbl_sha = compute_sha256(dest_lbl)
        if dest_lbl_sha != row["label_sha256"]:
            raise ValueError(f"Destination label hash altered: {dest_lbl}")

        src_img_sha = compute_sha256(src_img)
        if src_img_sha != row["image_sha256"]:
            raise ValueError(f"Source v2 image hash altered after export: {src_img}")
        src_lbl_sha = compute_sha256(src_lbl)
        if src_lbl_sha != row["label_sha256"]:
            raise ValueError(f"Source v2 label hash altered after export: {src_lbl}")

    validation_report = {
        "status": "PASS",
        "source_v2_copied_sha_verified": "PASS",
        "source_v2_post_export_sha_verified": "PASS",
        "user_regression_train_exclusion": "PASS",
        "challenge_all_train_exclusion": "PASS",
        "new_real_source_dest_sha_verified": "PASS",
        "test_val_exact_match_v2": "PASS",
        "groups_train_challenge_disjoint": "PASS",
        "total_images_validated": sum(split_img_counts.values()) + len(ch_img_paths),
        "total_labels_validated": sum(split_lbl_counts.values()) + len(ch_lbl_paths),
        "total_boxes_validated": total_boxes,
        "splits": {
            s: {
                "images": split_img_counts[s],
                "labels": split_lbl_counts[s],
                "boxes_class_0_hat": class_box_counts[s][0],
                "boxes_class_1_person": class_box_counts[s][1],
            }
            for s in ("train", "val", "test")
        },
        "challenge": {
            "images": len(ch_img_paths),
            "labels": len(ch_lbl_paths),
            "boxes_class_0_hat": ch_box_counts[0],
            "boxes_class_1_person": ch_box_counts[1],
        },
        "yolo_format_checks": {
            "finite_coordinates": "PASS",
            "classes_valid": "PASS",
            "bounds_valid_tol_1e-5": "PASS",
            "positive_width_height": "PASS",
            "stem_sets_exact_match": "PASS",
        },
    }
    (OUT_DIR / "validation.json").write_text(json.dumps(validation_report, indent=2), encoding="utf-8")

    all_coverages = train_coverages + challenge_coverages
    combined_type_counts = {t: train_type_accepted[t] + challenge_type_accepted[t] for t in TYPES}

    quality_report = {
        "original_sha_unchanged": "PASS",
        "no_user_or_challenge_in_train": "PASS",
        "groups_train_challenge_disjoint": "PASS",
        "source_v2_counts": v2_split_counts,
        "split_counts": split_img_counts,
        "class_counts": {
            s: {"0_hat": class_box_counts[s][0], "1_person": class_box_counts[s][1]}
            for s in ("train", "val", "test")
        },
        "new_real_counts": {
            "train": len(accepted_train_reals),
            "challenge": len(accepted_test_reals),
            "total": len(accepted_train_reals) + len(accepted_test_reals),
        },
        "synthetic_counts": {
            "train": train_synthetic_count,
            "challenge": challenge_synthetic_count,
            "total": train_synthetic_count + challenge_synthetic_count,
        },
        "type_counts": combined_type_counts,
        "coverage_ranges": compute_coverage_stats(all_coverages),
        "synthetic_stats_by_split": {
            "train": {
                "accepted_per_type": train_type_accepted,
                "rejected_per_type": train_type_rejected,
                "total_accepted": train_synthetic_count,
                "total_rejected": sum(train_type_rejected.values()),
                "coverage": compute_coverage_stats(train_coverages),
            },
            "challenge": {
                "accepted_per_type": challenge_type_accepted,
                "rejected_per_type": challenge_type_rejected,
                "total_accepted": challenge_synthetic_count,
                "total_rejected": sum(challenge_type_rejected.values()),
                "coverage": compute_coverage_stats(challenge_coverages),
            },
        },
        "challenge_cases_count": len(challenge_cases),
    }
    (OUT_DIR / "quality-report.json").write_text(json.dumps(quality_report, indent=2), encoding="utf-8")
    (OUT_DIR / "provenance.json").write_text(json.dumps(provenance_entries, indent=2), encoding="utf-8")
    (OUT_DIR / "real-review.json").write_text(json.dumps(real_review_entries, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Step 9: Build Preview Contact Sheet
    # -----------------------------------------------------------------------
    print("\n[Step 9] Building preview.jpg contact sheet...")
    preview_samples: List[Tuple[Path, str, List[List[int]]]] = []

    # Pick samples representing each synthetic type from train
    for obj_type in TYPES:
        for p_entry in provenance_entries:
            if p_entry.get("synthetic") and p_entry.get("object_type") == obj_type and p_entry.get("split") == "train":
                p_img = Path(p_entry["image"]) if Path(p_entry["image"]).is_absolute() else OUT_DIR / p_entry["image"]
                p_lbl = (Path(p_entry["label"]) if Path(p_entry["label"]).is_absolute() else OUT_DIR / p_entry["label"]) if p_entry.get("label") else None
                boxes: List[List[int]] = []
                if p_lbl and p_lbl.exists():
                    img_w, img_h = validate_image_file(p_img)
                    yolo_boxes = validate_yolo_label_file(p_lbl, img_w, img_h)
                    for cls_id, xc, yc, nw, nh in yolo_boxes:
                        if cls_id == 1:
                            bx = int(round((xc - nw / 2.0) * img_w))
                            by = int(round((yc - nh / 2.0) * img_h))
                            bw = int(round(nw * img_w))
                            bh = int(round(nh * img_h))
                            boxes.append([bx, by, bw, bh])
                preview_samples.append((p_img, obj_type, boxes))
                break

    # Add real train samples
    for real_id in accepted_train_reals[:2]:
        p_img = OUT_DIR / "images" / "train" / f"pexels_{real_id}.jpg"
        preview_samples.append((p_img, f"real_train_{real_id}", TRAIN_REAL_CANDIDATES[real_id]))

    # Add challenge samples from DOCS_CHALLENGE_DIR
    for real_id in accepted_test_reals[:2]:
        p_img = DOCS_CHALLENGE_DIR / "images" / f"pexels_{real_id}.jpg"
        preview_samples.append((p_img, f"challenge_{real_id}", TEST_CHALLENGE_CANDIDATES[real_id]))

    tile_size = 320
    cols = 4
    rows = math.ceil(len(preview_samples) / cols)
    contact_sheet = Image.new("RGB", (cols * tile_size, rows * tile_size), color=(240, 240, 240))
    font = ImageFont.load_default()

    for idx, (img_p, label_text, boxes) in enumerate(preview_samples):
        if not img_p.exists():
            continue
        tile_src = Image.open(img_p).convert("RGB")
        orig_w, orig_h = tile_src.size
        tile_img = tile_src.resize((tile_size, tile_size), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(tile_img)

        # Draw bboxes scaled to tile using actual image dimensions
        for bx, by, bw, bh in boxes:
            sx = int(round(bx * tile_size / orig_w))
            sy = int(round(by * tile_size / orig_h))
            sw = int(round(bw * tile_size / orig_w))
            sh = int(round(bh * tile_size / orig_h))
            draw.rectangle([sx, sy, sx + sw, sy + sh], outline=(255, 40, 40), width=2)

        # Banner text
        draw.rectangle([0, 0, tile_size, 20], fill=(0, 0, 0))
        draw.text((6, 4), label_text, fill=(255, 255, 255), font=font)

        c = idx % cols
        r = idx // cols
        contact_sheet.paste(tile_img, (c * tile_size, r * tile_size))

    contact_sheet.save(OUT_DIR / "preview.jpg", format="JPEG", quality=90)
    print("Preview contact sheet saved.")

    # -----------------------------------------------------------------------
    # Step 10: Write README.md Documentation
    # -----------------------------------------------------------------------
    print("\n[Step 10] Writing README.md...")
    readme_content = f"""# SHWD Construction Occlusion Benchmark Dataset v3

## Overview
`shwd_construction_occlusion_v3` is a benchmark and augmentation dataset constructed to evaluate and improve YOLO detector robustness against unhelmeted head occlusions on construction sites.

- **Base Dataset**: `shwd_construction_v2` (physically copied with SHA-256 byte verification preserved: {v2_split_counts['train']} train, {v2_split_counts['val']} val, {v2_split_counts['test']} test).
- **YOLO Classes**:
  - `0`: `hat` (worn safety helmet).
  - `1`: `person` (unhelmeted head; head region only, not full body).
- **Physical Integrity**: All base images and annotations are physically copied via `shutil.copy2` with SHA-256 byte verification preserved.

## Disclosures & Methodology

### 1. Reviewed Manual AI Annotations Disclosure
All newly accepted real construction images (`pexels_*`) were visually audited and labeled using reviewed manual AI annotations. **No independent human re-annotation** was conducted for these candidate labels. Negative labels were strictly withheld when helmet presence could not be confirmed with certainty.

### 2. 2D Procedural Overlays on Real Construction Scenes
All synthetic samples (`occ_*`) represent 2D procedurally generated overlays (`book_roof`, `closed_notebook`, `cardboard_box`, `fabric_bag`, `cloth`, `wood_board`) placed onto real construction photos from the verified negative supplement set.
- **2D Procedural Overlays, Not 3D Rendered Objects**: Overlays are procedurally rendered 2D textured polygons simulating typical head-level occluding objects, not 3D physics-based object captures.
- **Coverage**: Overlays provide partial upper head coverage between 30% and 60% with safety overlap constraints on adjacent heads.
- **Label Preservation**: Original YOLO bounding box annotations from parent negative images are preserved byte-for-byte identical, ensuring head detection heads learn to detect occluded heads without bounding box shift.

### 3. Isolated Challenge Suite (`docs/model-quality/occlusion-challenge-v1/`)
An isolated challenge test suite is maintained strictly outside standard `data.yaml` YOLO splits:
- Real challenge images from distinct disjoint source groups (`vikesh-cement2026`, `sandworkers-dhaka`).
- Heldout synthetic occlusion variants generated using heldout parameter seeds.
- Known user regression benchmark case (`camera-crop.png`).
- Strict SHA isolation: No challenge or regression images share SHA-256 hashes with the training split.

### 4. Licenses & Provenance
- **Base SHWD Dataset**: Refer to original SHWD source dataset attribution.
- **Negative Supplement Parents**: Retain CC BY-NC-SA 4.0 and Pexels license conditions as documented in `supplement-provenance.json` (copied from `helmet_construction_supplement_v1/manifest.json`).
- **New Real Images**: Pexels License terms (see `real-review.json` for individual source URLs and review status).
- **User Regression Test Asset**: Proprietary regression test image, held out in challenge suite.

### 5. Benchmark Scope & Disclaimer
This release provides an empirical benchmark dataset and training augmentations to evaluate and improve occlusion sensitivity. It does not claim an automatic or complete fix for all occlusion failure modes, nor does it replace comprehensive domain-specific validation.
"""
    (OUT_DIR / "README.md").write_text(readme_content, encoding="utf-8")
    print(f"\nExport complete! Successfully created {OUT_DIR} and {DOCS_CHALLENGE_DIR}.")


if __name__ == "__main__":
    main()
