#!/usr/bin/env python3
"""prepare_supplement_candidates.py - Intake validator and deduplicator for candidate supplement images.

CLI Usage:
  python scripts/prepare_supplement_candidates.py \\
      --candidates PATH \\
      --existing-manifest PATH \\
      --existing-root PATH \\
      --output PATH \\
      [--limit N]

Options:
  --candidates PATH         Path to candidate pool JSON array file.
  --existing-manifest PATH  Path to existing dataset manifest JSON (array or {"records": [...]}).
  --existing-root PATH      Root directory where existing dataset image paths resolve.
  --output PATH             Target directory for intake output (must NOT exist; refused if present).
  --limit N                 Maximum candidate images to retain into candidates.json (default: 2000).

Technical Checks vs Semantic Annotation Accuracy:
  1. Technical checks performed by this intake tool:
     - Image file existence and Pillow decodability.
     - Dimension verification (minimum 320x240 resolution).
     - Deterministic byte SHA-256 and decoded canonical RGB pixel hash computation.
     - Exact deduplication against the existing frozen dataset (9000 images) and prior candidates.
     - Provenance validation (non-empty safe ID, http(s) source_url and source_page, license).
     - Strict prohibition of inferred licenses.
     - YOLO format syntactical validation (class 0 or 1, exactly 5 fields per non-empty line,
       positive dimensions, coordinates bounded in [0, 1] within 1e-5 tolerance).
     - Safe record ID ASCII character enforcement.

  2. Semantic annotation accuracy NOT verified by this tool:
     - Technical validity does NOT guarantee labels correspond to actual visual ground truth.
     - Empty label files qualify as background negative candidates but NEVER imply the absence
       of visible heads, helmets, or workers in the visual scene.
     - 'confirmed' construction_status is purely a metadata declaration from source and DOES NOT
       constitute visual confirmation or safety compliance certification.
     - Near-duplicate, scene-level deduplication, and visual quality review gates remain PENDING.
     - Candidates are strictly NOT ready for training (status: NOT_READY_FOR_TRAINING).
     - No train/val/test splits are assigned; frozen dataset remains untouched (9000 images).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from PIL import Image

BOX_EDGE_TOLERANCE: float = 1e-5
MIN_WIDTH, MIN_HEIGHT = 320, 240
SAFE_REC_ID_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
WINDOWS_DEVICE_NAMES: Set[str] = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


def is_valid_record_id(raw_id: Any) -> bool:
    """Validate that record ID is a non-empty, safe ASCII basename and not a Windows device name."""
    if not isinstance(raw_id, str) or not raw_id:
        return False
    if raw_id in (".", "..") or raw_id.endswith((".", " ")) or any(c in raw_id for c in (":", "/", "\\")):
        return False
    if not SAFE_REC_ID_REGEX.fullmatch(raw_id):
        return False
    return raw_id.split(".")[0].upper() not in WINDOWS_DEVICE_NAMES


def is_http_url(url: Any) -> bool:
    """Check that value is an absolute HTTP(S) URL with a real host."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def compute_hashes(img_bytes: bytes) -> Tuple[str, str, int, int]:
    """Compute exact byte SHA-256 and decoded canonical RGB pixel hash (dimension + raw RGB)."""
    file_sha256 = hashlib.sha256(img_bytes).hexdigest()
    with Image.open(io.BytesIO(img_bytes)) as pil_img:
        width, height = pil_img.size
        rgb_img = pil_img.convert("RGB")
        hasher = hashlib.sha256()
        hasher.update(f"{width}x{height}_RGB:".encode("ascii"))
        hasher.update(rgb_img.tobytes())
        pixel_sha256 = hasher.hexdigest()
    return file_sha256, pixel_sha256, width, height


def validate_yolo_label(
    label_path: Path,
) -> Tuple[bool, Optional[str], List[Tuple[int, float, float, float, float]], int, int, str]:
    """Validate YOLO label format: 5 tokens/line, class 0/1, coordinates in [0, 1] (tol 1e-5)."""
    if not label_path.is_file():
        return False, "label_file_not_found", [], 0, 0, ""
    try:
        lbl_bytes = label_path.read_bytes()
        lbl_sha256 = hashlib.sha256(lbl_bytes).hexdigest()
        text = lbl_bytes.decode("utf-8")
    except Exception as err:
        return False, f"label_read_or_decode_error_{err}", [], 0, 0, ""

    boxes: List[Tuple[int, float, float, float, float]] = []
    hat_count, person_count, tol = 0, 0, BOX_EDGE_TOLERANCE
    for line_idx, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) != 5:
            return False, f"line_{line_idx}_expected_5_fields_got_{len(tokens)}", [], 0, 0, lbl_sha256
        if tokens[0] not in ("0", "1"):
            return False, f"line_{line_idx}_invalid_class_{tokens[0]}", [], 0, 0, lbl_sha256
        cls_id = int(tokens[0])
        try:
            xc, yc, w, h = float(tokens[1]), float(tokens[2]), float(tokens[3]), float(tokens[4])
        except ValueError:
            return False, f"line_{line_idx}_non_float_coordinate", [], 0, 0, lbl_sha256
        if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(w) and math.isfinite(h)):
            return False, f"line_{line_idx}_non_finite_coordinate", [], 0, 0, lbl_sha256
        if w <= 0.0 or h <= 0.0:
            return False, f"line_{line_idx}_non_positive_dimension", [], 0, 0, lbl_sha256
        xmin, xmax, ymin, ymax = xc - (w / 2.0), xc + (w / 2.0), yc - (h / 2.0), yc + (h / 2.0)
        if (xmin < -tol or ymin < -tol or xmax > 1.0 + tol or ymax > 1.0 + tol
                or xc < -tol or xc > 1.0 + tol or yc < -tol or yc > 1.0 + tol
                or w > 1.0 + tol or h > 1.0 + tol):
            return False, f"line_{line_idx}_coordinates_out_of_bounds", [], 0, 0, lbl_sha256
        boxes.append((cls_id, xc, yc, w, h))
        if cls_id == 0:
            hat_count += 1
        else:
            person_count += 1
    return True, None, boxes, hat_count, person_count, lbl_sha256


def load_manifest_records(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load records array from manifest file (array or object with 'records')."""
    if not manifest_path.is_file():
        sys.stderr.write(f"Error: manifest file not found: {manifest_path}\n")
        sys.exit(1)
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as err:
        sys.stderr.write(f"Error: failed to parse existing manifest JSON: {err}\n")
        sys.exit(1)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        return data["records"]
    sys.stderr.write("Error: existing manifest must be an array or object with 'records' list.\n")
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local curation intake tool for supplement candidate images.")
    parser.add_argument("--candidates", required=True, type=Path, help="Path to input candidates JSON file.")
    parser.add_argument("--existing-manifest", required=True, type=Path, help="Path to existing dataset manifest JSON.")
    parser.add_argument("--existing-root", required=True, type=Path, help="Root directory for existing images.")
    parser.add_argument("--output", required=True, type=Path, help="Target output directory (must NOT exist).")
    parser.add_argument("--limit", type=int, default=2000, help="Maximum candidates to retain (default: 2000).")
    args = parser.parse_args()

    if args.limit < 0:
        sys.stderr.write("Error: --limit must be zero or greater.\n")
        sys.exit(1)

    output_dir = args.output.resolve()
    if output_dir.exists():
        sys.stderr.write(f"Error: output directory already exists: {output_dir}\n")
        sys.exit(1)

    existing_root = args.existing_root.resolve()
    if not existing_root.is_dir():
        sys.stderr.write(f"Error: existing root directory not found: {existing_root}\n")
        sys.exit(1)

    manifest_records = load_manifest_records(args.existing_manifest.resolve())

    candidates_path = args.candidates.resolve()
    if not candidates_path.is_file():
        sys.stderr.write(f"Error: candidates file not found: {candidates_path}\n")
        sys.exit(1)
    try:
        with open(candidates_path, "r", encoding="utf-8") as f:
            candidates_data = json.load(f)
    except Exception as err:
        sys.stderr.write(f"Error: failed to parse candidates JSON: {err}\n")
        sys.exit(1)
    if not isinstance(candidates_data, list):
        sys.stderr.write("Error: candidates JSON must be an array of objects.\n")
        sys.exit(1)

    existing_file_hashes: Set[str] = set()
    existing_pixel_hashes: Set[str] = set()
    existing_source_groups: Set[str] = set()

    for idx, rec in enumerate(manifest_records):
        if not isinstance(rec, dict):
            sys.stderr.write(f"Error: existing record at index {idx} is not an object.\n")
            sys.exit(1)
        raw_img = rec.get("image") or rec.get("image_path")
        if not isinstance(raw_img, str) or not raw_img.strip():
            sys.stderr.write(f"Error: existing record at index {idx} has missing image path.\n")
            sys.exit(1)
        img_p = Path(raw_img.strip())
        img_p = (existing_root / img_p).resolve() if not img_p.is_absolute() else img_p.resolve()
        if not img_p.is_file():
            sys.stderr.write(f"Error: existing image file missing: {img_p}\n")
            sys.exit(1)
        try:
            f_sha, p_sha, _, _ = compute_hashes(img_p.read_bytes())
        except Exception as err:
            sys.stderr.write(f"Error: failed to decode existing image {img_p}: {err}\n")
            sys.exit(1)
        existing_file_hashes.add(f_sha)
        existing_pixel_hashes.add(p_sha)
        grp = rec.get("source_group") or rec.get("group")
        if isinstance(grp, str) and grp.strip():
            existing_source_groups.add(grp.strip())

    cand_parent = candidates_path.parent
    seen_cand_ids, seen_cand_file_hashes, seen_cand_pixel_hashes = set(), set(), set()
    eligible_records: List[Dict[str, Any]] = []
    rejected_records: List[Dict[str, Any]] = []

    for idx, cand in enumerate(candidates_data):
        if not isinstance(cand, dict):
            rejected_records.append({"id": f"non_object_{idx}", "reasons": ["record_is_not_an_object"]})
            continue

        reasons: List[str] = []
        raw_id = cand.get("id")
        if not is_valid_record_id(raw_id):
            reasons.append("invalid_or_missing_id")
        if not is_http_url(cand.get("source_url")):
            reasons.append("invalid_or_missing_source_url")
        if not is_http_url(cand.get("source_page")):
            reasons.append("invalid_or_missing_source_page")

        raw_lic = cand.get("license")
        if not isinstance(raw_lic, str) or not raw_lic.strip():
            reasons.append("missing_license")
        elif "inferred" in raw_lic.strip().lower():
            reasons.append("inferred_license_prohibited")

        raw_sg = cand.get("source_group")
        if not isinstance(raw_sg, str) or not raw_sg.strip():
            reasons.append("missing_source_group")

        c_status, a_status = cand.get("construction_status"), cand.get("annotation_status")
        if c_status not in ("pending", "confirmed"):
            reasons.append("invalid_construction_status")
        if a_status not in ("source_annotations", "reviewed"):
            reasons.append("invalid_annotation_status")

        tags = cand.get("tags")
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            reasons.append("invalid_tags")

        raw_img, img_p, f_sha, p_sha, width, height = cand.get("image"), None, None, None, None, None
        if not isinstance(raw_img, str) or not raw_img.strip():
            reasons.append("missing_image_path")
        else:
            img_p = Path(raw_img.strip())
            img_p = (cand_parent / img_p).resolve() if not img_p.is_absolute() else img_p.resolve()
            if not img_p.is_file():
                reasons.append("image_file_not_found")
            else:
                try:
                    f_sha, p_sha, width, height = compute_hashes(img_p.read_bytes())
                    if width < MIN_WIDTH or height < MIN_HEIGHT:
                        reasons.append(f"dimensions_below_minimum_{width}x{height}")
                except Exception as err:
                    reasons.append(f"image_decode_failed_{err}")

        raw_lbl, lbl_p, lbl_sha, boxes, hat_count, person_count = cand.get("label"), None, "", [], 0, 0
        if not isinstance(raw_lbl, str) or not raw_lbl.strip():
            reasons.append("missing_label_path")
        else:
            lbl_p = Path(raw_lbl.strip())
            lbl_p = (cand_parent / lbl_p).resolve() if not lbl_p.is_absolute() else lbl_p.resolve()
            lbl_ok, lbl_err, boxes, hat_count, person_count, lbl_sha = validate_yolo_label(lbl_p)
            if not lbl_ok:
                reasons.append(f"malformed_label_{lbl_err}")

        if not reasons:
            if f_sha in existing_file_hashes:
                reasons.append("duplicate_file_sha256_existing")
            if p_sha in existing_pixel_hashes:
                reasons.append("duplicate_pixel_sha256_existing")
            if str(raw_id) in seen_cand_ids:
                reasons.append("duplicate_candidate_id")
            if f_sha in seen_cand_file_hashes:
                reasons.append("duplicate_file_sha256_candidate")
            if p_sha in seen_cand_pixel_hashes:
                reasons.append("duplicate_pixel_sha256_candidate")

        if reasons:
            rejected_records.append({
                "id": raw_id,
                "reasons": reasons,
                "image": raw_img,
                "label": raw_lbl,
                "source_group": raw_sg,
                "source_url": cand.get("source_url"),
                "license": raw_lic,
            })
        else:
            assert f_sha is not None and p_sha is not None and img_p is not None and lbl_p is not None
            seen_cand_ids.add(str(raw_id))
            seen_cand_file_hashes.add(f_sha)
            seen_cand_pixel_hashes.add(p_sha)

            sg_str = str(raw_sg).strip()
            sg_match = sg_str in existing_source_groups

            eligible_records.append({
                "id": str(raw_id),
                "image": raw_img,
                "label": raw_lbl,
                "original_image": raw_img,
                "original_label": raw_lbl,
                "resolved_image_path": str(img_p),
                "resolved_label_path": str(lbl_p),
                "file_sha256": f_sha,
                "pixel_sha256": p_sha,
                "label_sha256": lbl_sha,
                "width": width,
                "height": height,
                "source_url": str(cand.get("source_url")).strip(),
                "source_page": str(cand.get("source_page")).strip(),
                "license": str(raw_lic).strip(),
                "source_group": sg_str,
                "construction_status": c_status,
                "annotation_status": a_status,
                "tags": tags,
                "class_counts": {"0": hat_count, "1": person_count},
                "hat_count": hat_count,
                "person_count": person_count,
                "box_count": len(boxes),
                "pending_visual_review": True,
                "annotation_review_complete": False,
                "source_group_matches_existing": sg_match,
                "held_from_clean_evaluation": sg_match,
                "mixed_scene_risk": sg_match,
                "acceptance_prohibited": True,
                "gates": {"visual_review": "pending", "near_duplicate": "pending", "scene_review": "pending"},
            })

    limit = args.limit
    selected_records = eligible_records[:limit]
    deferred_records = eligible_records[limit:]

    source_counts: Dict[str, int] = defaultdict(int)
    for r in selected_records:
        source_counts[r["source_group"]] += 1

    input_source_counts: Dict[str, int] = defaultdict(int)
    for c in candidates_data:
        if isinstance(c, dict) and isinstance(c.get("source_group"), str):
            input_source_counts[c["source_group"].strip()] += 1

    license_counts: Dict[str, int] = defaultdict(int)
    for r in selected_records:
        license_counts[r["license"]] += 1

    sg_matches_count = sum(1 for r in selected_records if r["source_group_matches_existing"])

    summary = {
        "status": "NOT_READY_FOR_TRAINING",
        "certification": "none",
        "acceptance_prohibited": True,
        "input": len(candidates_data),
        "eligible": len(eligible_records),
        "selected": len(selected_records),
        "rejected": len(rejected_records),
        "limit_deferred": len(deferred_records),
        "limit-deferred": len(deferred_records),
        "input_count": len(candidates_data),
        "eligible_count": len(eligible_records),
        "selected_count": len(selected_records),
        "rejected_count": len(rejected_records),
        "limit_deferred_count": len(deferred_records),
        "counts": {
            "input": len(candidates_data),
            "eligible": len(eligible_records),
            "selected": len(selected_records),
            "rejected": len(rejected_records),
            "limit_deferred": len(deferred_records),
            "limit-deferred": len(deferred_records),
        },
        "source_counts": dict(source_counts),
        "selected_source_counts": dict(source_counts),
        "input_source_counts": dict(input_source_counts),
        "license_counts": dict(license_counts),
        "source_group_matches_existing_count": sg_matches_count,
        "deferred_candidate_ids": [r["id"] for r in deferred_records],
        "pending_review_gates": {
            "visual_review": "pending",
            "near_duplicate_review": "pending",
            "scene_review": "pending",
            "annotation_accuracy_review": "pending",
        },
        "caveats": [
            "NOT_READY_FOR_TRAINING: intake candidates are not certified or accepted for training.",
            "Technical checks (dimensions, YOLO format, SHA256/pixel deduplication) do not guarantee semantic annotation accuracy.",
            "Empty label files indicate background negative candidates but do not imply or prove absence of visible heads.",
            "Declared construction_status is an unverified metadata declaration, not visual certification.",
            "Near-duplicate and scene-level deduplication has not been performed; review gates remain pending.",
            "Candidates matching existing source_groups are flagged and held from clean evaluation.",
            "No train/val/test splits assigned; frozen dataset remains untouched (9000 images: 6300/1350/1350).",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    with open(output_dir / "candidates.json", "w", encoding="utf-8") as f:
        json.dump(selected_records, f, indent=2, allow_nan=False)
    with open(output_dir / "rejected.json", "w", encoding="utf-8") as f:
        json.dump(rejected_records, f, indent=2, allow_nan=False)
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    sys.exit(0)


if __name__ == "__main__":
    main()
