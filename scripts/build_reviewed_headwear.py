#!/usr/bin/env python3
"""build_reviewed_headwear.py - Standalone reviewed headwear dataset exporter and validator.

CLI:
  --manifest PATH     Input manifest JSON file path.
  --output PATH       Target export directory path (required unless --check-only).
  --check-only        Run all preflight integrity checks without writing outputs.

Preflight invariants:
  - Unique, valid record IDs (portable safe basename ASCII [A-Za-z0-9][A-Za-z0-9_.-]{0,119},
    rejecting '.', '..', trailing dot/space, colons/slashes, and Windows device basenames).
  - review_status == 'accepted' only (coordinator-approved conversion, not independent human review).
  - Required non-empty source_group, source, and license.
  - Splits: train, val, test only.
  - Group leakage: a source_group must belong to exactly one split.
  - Image duplicates: exact file SHA256 and decoded RGB pixel SHA256 (canonical dimension+RGB
    prefixed) must be globally unique across all splits.
  - Labels: YOLO format (0=worn construction hardhat, 1=visible human head without construction hardhat).
    True finite integer class tokens ('0' or '1', not int(float)).
    Exactly 5 fields per non-empty line.
    Normalized finite coordinates, positive width/height, valid edges tolerance 1e-5.
    Empty labels allowed as reviewed background negatives (not evidence of head subtype).
  - Subtypes: must belong to REQUIRED_SUBTYPES (unknown strings / misspellings rejected).
  - Seen-by weights: every entry must be a 64-hex SHA256 hash (normalized lowercase).
  - Synthetic parent invariants:
    synthetic=True requires parent_id present in manifest with matching source_group AND split.
    Synthetic val/test records are rejected (real evaluation benchmark only).
    Synthetic records are never counted as new real evidence.
  - Destination directory containment: resolved export paths must remain strictly within
    images/split and labels/split.
  - Ancestor protection: output directory must not exist (on build) and cannot be an ancestor of
    or identical to any source image, label, or manifest path.
  - Post-flight verification: byte SHA validation of copied files before claiming success.
  - On build failure: writes FAILED.json if target directory was created.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import sys
import traceback
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image
import yaml

REQUIRED_SUBTYPES: List[str] = [
    "worn_construction_hardhat",
    "bare_head",
    "baseball_cap",
    "knit_beanie",
    "motorcycle_helmet",
    "bicycle_sports_helmet",
    "hood_or_cloth",
    "book_notebook",
    "box_bag_board",
    "detached_construction_hardhat",
]
REQUIRED_SUBTYPES_SET: Set[str] = set(REQUIRED_SUBTYPES)

VALID_SPLITS: Set[str] = {"train", "val", "test"}
VALID_ORIGINS: Set[str] = {"base", "supplement"}
BOX_EDGE_TOLERANCE: float = 1e-5

SAFE_REC_ID_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
WINDOWS_DEVICE_NAMES: Set[str] = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}
SHA256_HEX_REGEX = re.compile(r"^[0-9a-fA-F]{64}$")


class ValidationError(Exception):
    """Raised when any preflight, structural, or data integrity invariant fails."""
    pass


def validate_record_id(raw_id: Any, index: Optional[int] = None) -> str:
    """Validate that record ID is a portable safe basename and not a Windows device name."""
    loc = f"Record at index {index}" if index is not None else "Record id"
    if not isinstance(raw_id, str) or not raw_id:
        raise ValidationError(f"{loc} has missing or empty 'id' (got {raw_id!r}).")
    if raw_id in (".", ".."):
        raise ValidationError(f"{loc} id '{raw_id}' is invalid: '.' and '..' are forbidden.")
    if raw_id.endswith(".") or raw_id.endswith(" "):
        raise ValidationError(f"{loc} id '{raw_id}' is invalid: trailing dot or space forbidden.")
    if any(c in raw_id for c in (":", "/", "\\")):
        raise ValidationError(
            f"{loc} id '{raw_id}' is invalid: colons, slashes, and backslashes are forbidden."
        )
    if not SAFE_REC_ID_REGEX.fullmatch(raw_id):
        raise ValidationError(
            f"{loc} id '{raw_id}' is invalid: must match ASCII pattern [A-Za-z0-9][A-Za-z0-9_.-]{{0,119}}."
        )
    base_stem = raw_id.split(".")[0].upper()
    if base_stem in WINDOWS_DEVICE_NAMES:
        raise ValidationError(
            f"{loc} id '{raw_id}' is invalid: Windows reserved device basename '{base_stem}' is forbidden."
        )
    return raw_id


def check_ancestor_constraint(output_dir: Path, target_path: Path, target_label: str) -> None:
    """Ensure output_dir is not an ancestor of or identical to target_path."""
    resolved_out = output_dir.resolve()
    resolved_target = target_path.resolve()
    if resolved_out == resolved_target or resolved_out in resolved_target.parents:
        raise ValidationError(
            f"Output directory '{resolved_out}' cannot be an ancestor of or identical to "
            f"{target_label} '{resolved_target}'."
        )


def validate_label_content(
    label_bytes: bytes,
    record_id: str,
    label_path: Path,
) -> Tuple[List[Tuple[int, float, float, float, float]], int, int]:
    """Parse and validate YOLO label contents.

    Returns:
        (boxes, hat_count, person_count)
    """
    try:
        text = label_bytes.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ValidationError(
            f"Record '{record_id}': label file '{label_path}' is not valid UTF-8: {err}"
        ) from err

    lines = text.splitlines()
    boxes: List[Tuple[int, float, float, float, float]] = []
    hat_count = 0
    person_count = 0

    for line_idx, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue

        tokens = line.split()
        if len(tokens) != 5:
            raise ValidationError(
                f"Record '{record_id}': label line {line_idx} does not have exactly 5 fields "
                f"(found {len(tokens)}): '{line}'"
            )

        cls_token = tokens[0]
        # Must be original finite true ints for classes 0/1 (not int(float) like 0.0 or 1.0)
        if cls_token not in ("0", "1"):
            raise ValidationError(
                f"Record '{record_id}': label line {line_idx} class token must be true int '0' or '1' "
                f"(not int(float)), got '{cls_token}'"
            )
        cls_id = int(cls_token)

        try:
            x_center = float(tokens[1])
            y_center = float(tokens[2])
            width = float(tokens[3])
            height = float(tokens[4])
        except ValueError as err:
            raise ValidationError(
                f"Record '{record_id}': label line {line_idx} contains non-float coordinate: '{line}'"
            ) from err

        if not (
            math.isfinite(x_center)
            and math.isfinite(y_center)
            and math.isfinite(width)
            and math.isfinite(height)
        ):
            raise ValidationError(
                f"Record '{record_id}': label line {line_idx} contains non-finite coordinate values: '{line}'"
            )

        if width <= 0.0 or height <= 0.0:
            raise ValidationError(
                f"Record '{record_id}': label line {line_idx} has non-positive width/height "
                f"(w={width}, h={height}): '{line}'"
            )

        tol = BOX_EDGE_TOLERANCE
        x_min = x_center - (width / 2.0)
        x_max = x_center + (width / 2.0)
        y_min = y_center - (height / 2.0)
        y_max = y_center + (height / 2.0)

        if (
            x_min < -tol
            or y_min < -tol
            or x_max > 1.0 + tol
            or y_max > 1.0 + tol
            or x_center < -tol
            or x_center > 1.0 + tol
            or y_center < -tol
            or y_center > 1.0 + tol
            or width > 1.0 + tol
            or height > 1.0 + tol
        ):
            raise ValidationError(
                f"Record '{record_id}': label line {line_idx} box exceeds normalized [0, 1] bounds "
                f"with tolerance {tol}: center=({x_center}, {y_center}), size=({width}, {height}), "
                f"edges=[{x_min}, {y_min}, {x_max}, {y_max}]"
            )

        boxes.append((cls_id, x_center, y_center, width, height))
        if cls_id == 0:
            hat_count += 1
        elif cls_id == 1:
            person_count += 1

    return boxes, hat_count, person_count


def preflight_records(
    manifest_data: Dict[str, Any],
    manifest_path: Path,
    output_dir: Optional[Path],
) -> List[Dict[str, Any]]:
    """Run all preflight validations on manifest and records before any output mutation."""
    if not isinstance(manifest_data, dict):
        raise ValidationError("Manifest root must be a JSON object.")

    records = manifest_data.get("records")
    if not isinstance(records, list):
        raise ValidationError("Manifest must contain a 'records' array.")

    notes = manifest_data.get("notes")
    if notes is not None and not isinstance(notes, list):
        raise ValidationError("Manifest 'notes' field, if provided, must be an array.")

    manifest_parent = manifest_path.parent.resolve()
    seen_ids: Set[str] = set()
    records_by_id: Dict[str, Dict[str, Any]] = {}
    group_to_splits: Dict[str, Set[str]] = defaultdict(set)
    file_sha_to_record: Dict[str, str] = {}
    pixel_sha_to_record: Dict[str, str] = {}

    processed_records: List[Dict[str, Any]] = []

    for index, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValidationError(f"Record at index {index} is not a JSON object.")

        rec_id = validate_record_id(rec.get("id"), index=index)

        if rec_id in seen_ids:
            raise ValidationError(f"Duplicate record id found: '{rec_id}'.")
        seen_ids.add(rec_id)
        records_by_id[rec_id] = rec

        review_status = rec.get("review_status")
        if review_status != "accepted":
            raise ValidationError(
                f"Record '{rec_id}': review_status must be 'accepted', got '{review_status}'. "
                "Pending or rejected records cannot be exported."
            )

        split = rec.get("split")
        if split not in VALID_SPLITS:
            raise ValidationError(
                f"Record '{rec_id}': invalid split '{split}'. Must be one of {sorted(VALID_SPLITS)}."
            )

        source_group = rec.get("source_group")
        if not isinstance(source_group, str) or not source_group.strip():
            raise ValidationError(f"Record '{rec_id}': required 'source_group' must be a non-empty string.")
        source_group = source_group.strip()
        group_to_splits[source_group].add(split)

        source = rec.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValidationError(f"Record '{rec_id}': required 'source' must be a non-empty string.")

        license_name = rec.get("license")
        if not isinstance(license_name, str) or not license_name.strip():
            raise ValidationError(f"Record '{rec_id}': required 'license' must be a non-empty string.")

        construction_context = rec.get("construction_context")
        if not isinstance(construction_context, bool):
            raise ValidationError(
                f"Record '{rec_id}': 'construction_context' must be a boolean (got {type(construction_context).__name__})."
            )

        synthetic = rec.get("synthetic")
        if not isinstance(synthetic, bool):
            raise ValidationError(
                f"Record '{rec_id}': 'synthetic' must be a boolean (got {type(synthetic).__name__})."
            )

        # Invariant: reject synthetic from val/test benchmark
        if synthetic and split in ("val", "test"):
            raise ValidationError(
                f"Record '{rec_id}': synthetic record found in split '{split}'. "
                "Synthetic val/test records are strictly rejected from default unified benchmark."
            )

        subtypes = rec.get("subtypes")
        if not isinstance(subtypes, list):
            raise ValidationError(
                f"Record '{rec_id}': 'subtypes' must be an array of strings (may be empty if unreviewed)."
            )
        for s in subtypes:
            if not isinstance(s, str):
                raise ValidationError(
                    f"Record '{rec_id}': subtype entry must be a string, got {type(s).__name__}."
                )
            if s not in REQUIRED_SUBTYPES_SET:
                raise ValidationError(
                    f"Record '{rec_id}': unknown subtype '{s}'. "
                    f"Subtypes must belong to REQUIRED_SUBTYPES: {sorted(REQUIRED_SUBTYPES_SET)}"
                )

        seen_by_weights = rec.get("seen_by_weights")
        if not isinstance(seen_by_weights, list):
            raise ValidationError(
                f"Record '{rec_id}': 'seen_by_weights' must be an array of SHA-256 strings."
            )
        normalized_seen_by_weights: List[str] = []
        for idx, w in enumerate(seen_by_weights):
            if not isinstance(w, str):
                raise ValidationError(
                    f"Record '{rec_id}': seen_by_weights[{idx}] must be a string, got {type(w).__name__}."
                )
            w_clean = w.strip()
            if not SHA256_HEX_REGEX.fullmatch(w_clean):
                raise ValidationError(
                    f"Record '{rec_id}': seen_by_weights entry '{w}' is not a valid full 64-hex SHA-256 string."
                )
            normalized_seen_by_weights.append(w_clean.lower())

        origin = rec.get("origin")
        if origin not in VALID_ORIGINS:
            raise ValidationError(
                f"Record '{rec_id}': 'origin' must be one of {sorted(VALID_ORIGINS)}, got '{origin}'."
            )

        # Path resolution from manifest parent when relative
        raw_image_path = rec.get("image_path")
        if not isinstance(raw_image_path, str) or not raw_image_path.strip():
            raise ValidationError(f"Record '{rec_id}': 'image_path' must be a non-empty string.")
        resolved_img = Path(raw_image_path)
        if not resolved_img.is_absolute():
            resolved_img = (manifest_parent / resolved_img).resolve()
        else:
            resolved_img = resolved_img.resolve()

        if not resolved_img.is_file():
            raise ValidationError(f"Record '{rec_id}': source image file does not exist: '{resolved_img}'")

        raw_label_path = rec.get("label_path")
        if not isinstance(raw_label_path, str) or not raw_label_path.strip():
            raise ValidationError(f"Record '{rec_id}': 'label_path' must be a non-empty string.")
        resolved_lbl = Path(raw_label_path)
        if not resolved_lbl.is_absolute():
            resolved_lbl = (manifest_parent / resolved_lbl).resolve()
        else:
            resolved_lbl = resolved_lbl.resolve()

        if not resolved_lbl.is_file():
            raise ValidationError(f"Record '{rec_id}': source label file does not exist: '{resolved_lbl}'")

        if output_dir is not None:
            check_ancestor_constraint(output_dir, resolved_img, f"source image for record '{rec_id}'")
            check_ancestor_constraint(output_dir, resolved_lbl, f"source label for record '{rec_id}'")

        # Read image bytes and compute exact file SHA256
        try:
            img_bytes = resolved_img.read_bytes()
        except Exception as err:
            raise ValidationError(f"Record '{rec_id}': failed to read image file: {err}") from err

        img_sha256 = hashlib.sha256(img_bytes).hexdigest()
        if img_sha256 in file_sha_to_record:
            prev_id = file_sha_to_record[img_sha256]
            prev_rec = records_by_id[prev_id]
            raise ValidationError(
                f"Duplicate image file SHA256 '{img_sha256}' detected between record '{rec_id}' "
                f"(split '{split}') and record '{prev_id}' (split '{prev_rec.get('split')}'). "
                "Duplicates (cross-split or same-split) are strictly rejected."
            )
        file_sha_to_record[img_sha256] = rec_id

        # Open image with PIL, verify dimensions, decode RGB to compute pixel SHA256
        try:
            with Image.open(io.BytesIO(img_bytes)) as pil_img:
                width, height = pil_img.size
                if not (isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0):
                    raise ValidationError(
                        f"Record '{rec_id}': invalid PIL image dimensions ({width}x{height})."
                    )
                rgb_img = pil_img.convert("RGB")
                pixel_bytes = rgb_img.tobytes()
                pixel_hasher = hashlib.sha256()
                pixel_hasher.update(f"{width}x{height}_RGB:".encode("ascii"))
                pixel_hasher.update(pixel_bytes)
                pixel_sha256 = pixel_hasher.hexdigest()
        except Exception as err:
            if isinstance(err, ValidationError):
                raise
            raise ValidationError(
                f"Record '{rec_id}': PIL failed to decode image '{resolved_img}': {err}"
            ) from err

        if pixel_sha256 in pixel_sha_to_record:
            prev_id = pixel_sha_to_record[pixel_sha256]
            prev_rec = records_by_id[prev_id]
            raise ValidationError(
                f"Duplicate decoded RGB pixel SHA256 '{pixel_sha256}' detected between record '{rec_id}' "
                f"(split '{split}') and record '{prev_id}' (split '{prev_rec.get('split')}'). "
                "Decoded duplicates are strictly rejected."
            )
        pixel_sha_to_record[pixel_sha256] = rec_id

        # Read label bytes and compute label SHA256
        try:
            lbl_bytes = resolved_lbl.read_bytes()
        except Exception as err:
            raise ValidationError(f"Record '{rec_id}': failed to read label file: {err}") from err

        lbl_sha256 = hashlib.sha256(lbl_bytes).hexdigest()
        boxes, hat_objects, person_objects = validate_label_content(lbl_bytes, rec_id, resolved_lbl)

        suffix = resolved_img.suffix
        if not suffix:
            suffix = ".jpg"

        rel_output_image = f"images/{split}/{rec_id}{suffix}"
        rel_output_label = f"labels/{split}/{rec_id}.txt"

        if output_dir is not None:
            expected_img_dir = (output_dir / "images" / split).resolve()
            expected_lbl_dir = (output_dir / "labels" / split).resolve()
            chk_dest_img = (output_dir / rel_output_image).resolve()
            chk_dest_lbl = (output_dir / rel_output_label).resolve()
            try:
                chk_dest_img.relative_to(expected_img_dir)
            except ValueError:
                raise ValidationError(
                    f"Record '{rec_id}': destination image '{chk_dest_img}' escapes expected directory '{expected_img_dir}'."
                )
            if chk_dest_img.parent != expected_img_dir:
                raise ValidationError(
                    f"Record '{rec_id}': destination image '{chk_dest_img}' is not directly inside '{expected_img_dir}'."
                )
            try:
                chk_dest_lbl.relative_to(expected_lbl_dir)
            except ValueError:
                raise ValidationError(
                    f"Record '{rec_id}': destination label '{chk_dest_lbl}' escapes expected directory '{expected_lbl_dir}'."
                )
            if chk_dest_lbl.parent != expected_lbl_dir:
                raise ValidationError(
                    f"Record '{rec_id}': destination label '{chk_dest_lbl}' is not directly inside '{expected_lbl_dir}'."
                )

        processed_records.append({
            "id": rec_id,
            "split": split,
            "source_group": source_group,
            "source": source,
            "license": license_name,
            "review_status": review_status,
            "construction_context": construction_context,
            "synthetic": synthetic,
            "parent_id": rec.get("parent_id"),
            "subtypes": subtypes,
            "seen_by_weights": normalized_seen_by_weights,
            "origin": origin,
            "resolved_image_path": resolved_img,
            "resolved_label_path": resolved_lbl,
            "image_suffix": suffix,
            "image_sha256": img_sha256,
            "label_sha256": lbl_sha256,
            "pixel_sha256": pixel_sha256,
            "width": width,
            "height": height,
            "boxes": boxes,
            "hat_objects": hat_objects,
            "person_objects": person_objects,
            "rel_output_image": rel_output_image,
            "rel_output_label": rel_output_label,
        })

    # Group leakage invariant: source_group must appear in exactly one split
    for grp, splits in group_to_splits.items():
        if len(splits) > 1:
            raise ValidationError(
                f"Group leakage detected: source_group '{grp}' appears across multiple splits: {sorted(splits)}"
            )

    # Synthetic parent invariants
    for proc_rec in processed_records:
        if proc_rec["synthetic"]:
            parent_id = proc_rec["parent_id"]
            if not isinstance(parent_id, str) or not parent_id.strip():
                raise ValidationError(
                    f"Record '{proc_rec['id']}': synthetic record requires non-empty 'parent_id'."
                )
            parent_id = parent_id.strip()
            if parent_id not in records_by_id:
                raise ValidationError(
                    f"Record '{proc_rec['id']}': synthetic parent_id '{parent_id}' not found in records."
                )
            parent_rec = records_by_id[parent_id]
            if parent_rec.get("source_group") != proc_rec["source_group"]:
                raise ValidationError(
                    f"Record '{proc_rec['id']}': synthetic source_group '{proc_rec['source_group']}' "
                    f"does not match parent '{parent_id}' source_group '{parent_rec.get('source_group')}'."
                )
            if parent_rec.get("split") != proc_rec["split"]:
                raise ValidationError(
                    f"Record '{proc_rec['id']}': synthetic split '{proc_rec['split']}' "
                    f"does not match parent '{parent_id}' split '{parent_rec.get('split')}'."
                )

    return processed_records


def generate_statistics(processed_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute split counts, object counts, real/synthetic split counts, and subtype coverage."""
    split_counts: Dict[str, int] = {
        s: sum(1 for r in processed_records if r["split"] == s)
        for s in ("train", "val", "test")
    }
    split_counts["total"] = len(processed_records)

    object_counts: Dict[str, Dict[str, int]] = {}
    for s in ("train", "val", "test"):
        hats = sum(r["hat_objects"] for r in processed_records if r["split"] == s)
        persons = sum(r["person_objects"] for r in processed_records if r["split"] == s)
        object_counts[s] = {"hat": hats, "person": persons, "total": hats + persons}
    tot_hats = sum(r["hat_objects"] for r in processed_records)
    tot_persons = sum(r["person_objects"] for r in processed_records)
    object_counts["total"] = {
        "hat": tot_hats,
        "person": tot_persons,
        "total": tot_hats + tot_persons,
    }

    real_synthetic_split_counts: Dict[str, Dict[str, int]] = {}
    for s in ("train", "val", "test"):
        real_count = sum(1 for r in processed_records if r["split"] == s and not r["synthetic"])
        synth_count = sum(1 for r in processed_records if r["split"] == s and r["synthetic"])
        real_synthetic_split_counts[s] = {
            "real": real_count,
            "synthetic": synth_count,
            "total": real_count + synth_count,
        }
    tot_real = sum(1 for r in processed_records if not r["synthetic"])
    tot_synth = sum(1 for r in processed_records if r["synthetic"])
    real_synthetic_split_counts["total"] = {
        "real": tot_real,
        "synthetic": tot_synth,
        "total": tot_real + tot_synth,
    }

    subtype_reviewed_coverage_by_split: Dict[str, Dict[str, Any]] = {}
    for s in ("train", "val", "test"):
        recs_s = [r for r in processed_records if r["split"] == s]
        tot_s = len(recs_s)
        reviewed_s = sum(1 for r in recs_s if len(r["subtypes"]) > 0)
        unreviewed_s = tot_s - reviewed_s
        ratio_s = (reviewed_s / tot_s) if tot_s > 0 else 0.0
        subtype_reviewed_coverage_by_split[s] = {
            "reviewed_records": reviewed_s,
            "unreviewed_records": unreviewed_s,
            "total_records": tot_s,
            "coverage_ratio": ratio_s,
        }
    tot_all = len(processed_records)
    tot_reviewed = sum(1 for r in processed_records if len(r["subtypes"]) > 0)
    tot_unreviewed = tot_all - tot_reviewed
    subtype_reviewed_coverage_by_split["total"] = {
        "reviewed_records": tot_reviewed,
        "unreviewed_records": tot_unreviewed,
        "total_records": tot_all,
        "coverage_ratio": (tot_reviewed / tot_all) if tot_all > 0 else 0.0,
    }

    subtype_details: Dict[str, Any] = {}
    for st in REQUIRED_SUBTYPES:
        counts_by_split: Dict[str, int] = {}
        for s in ("train", "val", "test"):
            counts_by_split[s] = sum(
                1 for r in processed_records if r["split"] == s and st in r["subtypes"]
            )
        tot_st = sum(counts_by_split.values())
        counts_by_split["total"] = tot_st
        is_present = tot_st > 0
        subtype_details[st] = {
            "count_by_split": counts_by_split,
            "present": is_present,
            "status": "present" if is_present else "missing_or_unreviewed (unknown)",
        }

    present_subtypes = [st for st in REQUIRED_SUBTYPES if subtype_details[st]["present"]]
    missing_subtypes = [st for st in REQUIRED_SUBTYPES if not subtype_details[st]["present"]]

    missing_subtype_coverage = {
        "policy": "Missing/unreviewed is unknown not fabricated0 performance",
        "required_subtypes": REQUIRED_SUBTYPES,
        "present_subtypes": present_subtypes,
        "missing_subtypes": missing_subtypes,
        "subtype_details": subtype_details,
    }

    return {
        "split_counts": split_counts,
        "object_counts": object_counts,
        "real_synthetic_split_counts": real_synthetic_split_counts,
        "subtype_reviewed_coverage_by_split": subtype_reviewed_coverage_by_split,
        "missing_subtype_coverage": missing_subtype_coverage,
    }


def execute_build(
    manifest_data: Dict[str, Any],
    manifest_path: Path,
    output_dir: Path,
    processed_records: List[Dict[str, Any]],
) -> None:
    """Execute the file copying, report generation, and post-flight validation."""
    if output_dir.exists():
        raise ValidationError(f"Output folder already exists: '{output_dir}'. Must not exist prior to build.")

    try:
        # Create destination directories
        output_dir.mkdir(parents=True, exist_ok=False)
        reports_dir = output_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        for split in ("train", "val", "test"):
            (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        # Copy original files (no resize/re-encode) and verify byte SHA
        for rec in processed_records:
            split = rec["split"]
            expected_img_dir = (output_dir / "images" / split).resolve()
            expected_lbl_dir = (output_dir / "labels" / split).resolve()

            dest_img = (output_dir / rec["rel_output_image"]).resolve()
            dest_lbl = (output_dir / rec["rel_output_label"]).resolve()

            try:
                dest_img.relative_to(expected_img_dir)
            except ValueError:
                raise ValidationError(
                    f"Record '{rec['id']}': destination image '{dest_img}' escapes expected directory '{expected_img_dir}'."
                )
            if dest_img.parent != expected_img_dir:
                raise ValidationError(
                    f"Record '{rec['id']}': destination image '{dest_img}' is not directly inside '{expected_img_dir}'."
                )

            try:
                dest_lbl.relative_to(expected_lbl_dir)
            except ValueError:
                raise ValidationError(
                    f"Record '{rec['id']}': destination label '{dest_lbl}' escapes expected directory '{expected_lbl_dir}'."
                )
            if dest_lbl.parent != expected_lbl_dir:
                raise ValidationError(
                    f"Record '{rec['id']}': destination label '{dest_lbl}' is not directly inside '{expected_lbl_dir}'."
                )

            shutil.copy2(rec["resolved_image_path"], dest_img)
            shutil.copy2(rec["resolved_label_path"], dest_lbl)

            copied_img_sha = hashlib.sha256(dest_img.read_bytes()).hexdigest()
            if copied_img_sha != rec["image_sha256"]:
                raise RuntimeError(
                    f"Post-copy byte SHA mismatch for image '{dest_img}': "
                    f"expected {rec['image_sha256']}, got {copied_img_sha}"
                )

            copied_lbl_sha = hashlib.sha256(dest_lbl.read_bytes()).hexdigest()
            if copied_lbl_sha != rec["label_sha256"]:
                raise RuntimeError(
                    f"Post-copy byte SHA mismatch for label '{dest_lbl}': "
                    f"expected {rec['label_sha256']}, got {copied_lbl_sha}"
                )

        # Write data.yaml with absolute root and names 0: hat, 1: person
        data_yaml_dict = {
            "path": str(output_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {
                0: "hat",
                1: "person",
            },
        }
        with open(output_dir / "data.yaml", "w", encoding="utf-8") as f:
            yaml.dump(data_yaml_dict, f, sort_keys=False)

        # Write reports/split_manifest.csv
        split_manifest_path = reports_dir / "split_manifest.csv"
        with open(split_manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "id",
                "split",
                "output_image",
                "output_label",
                "image_sha256",
                "label_sha256",
                "pixel_sha256",
                "source_group",
                "source",
                "license",
                "synthetic",
                "subtypes",
                "seen_by_weights",
            ])
            for rec in processed_records:
                writer.writerow([
                    rec["id"],
                    rec["split"],
                    rec["rel_output_image"],
                    rec["rel_output_label"],
                    rec["image_sha256"],
                    rec["label_sha256"],
                    rec["pixel_sha256"],
                    rec["source_group"],
                    rec["source"],
                    rec["license"],
                    rec["synthetic"],
                    json.dumps(rec["subtypes"]),
                    json.dumps(rec["seen_by_weights"]),
                ])

        # Write reports/image_inventory.csv
        image_inventory_path = reports_dir / "image_inventory.csv"
        with open(image_inventory_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "width", "height", "hat_objects", "person_objects"])
            for rec in processed_records:
                writer.writerow([
                    rec["id"],
                    rec["width"],
                    rec["height"],
                    rec["hat_objects"],
                    rec["person_objects"],
                ])

        # Write statistics.json
        stats = generate_statistics(processed_records)
        with open(output_dir / "statistics.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

        # Write provenance.json
        provenance_dict = {
            "manifest_notes": manifest_data.get("notes", []),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_manifest": str(manifest_path.resolve()),
            "records": [
                {
                    "id": rec["id"],
                    "source_image_path": str(rec["resolved_image_path"]),
                    "source_label_path": str(rec["resolved_label_path"]),
                    "source_image_sha256": rec["image_sha256"],
                    "source_label_sha256": rec["label_sha256"],
                    "decoded_pixel_sha256": rec["pixel_sha256"],
                    "split": rec["split"],
                    "source_group": rec["source_group"],
                    "source": rec["source"],
                    "license": rec["license"],
                    "review_status": rec["review_status"],
                    "construction_context": rec["construction_context"],
                    "synthetic": rec["synthetic"],
                    "parent_id": rec["parent_id"],
                    "subtypes": rec["subtypes"],
                    "seen_by_weights": rec["seen_by_weights"],
                    "origin": rec["origin"],
                }
                for rec in processed_records
            ],
        }
        with open(output_dir / "provenance.json", "w", encoding="utf-8") as f:
            json.dump(provenance_dict, f, indent=2)

        # Write README.md with input notes and concise format/provenance statement
        manifest_notes = manifest_data.get("notes", [])
        if manifest_notes:
            notes_section = "\n".join(f"- {note}" for note in manifest_notes)
        else:
            notes_section = "- No input notes provided in manifest."

        missing_subtypes = stats["missing_subtype_coverage"]["missing_subtypes"]
        missing_text = ", ".join(missing_subtypes) if missing_subtypes else "None (all covered)"

        readme_text = f"""# Reviewed Headwear Dataset Export

## Input Manifest Notes
{notes_section}

## Export Summary
- Total exported records: {len(processed_records)}
- Splits: train={stats['split_counts']['train']}, val={stats['split_counts']['val']}, test={stats['split_counts']['test']}
- Object annotations:
  - Class 0 (worn construction safety hardhat): {stats['object_counts']['total']['hat']}
  - Class 1 (visible human head without construction hardhat): {stats['object_counts']['total']['person']}
  - Total boxes: {stats['object_counts']['total']['total']}
- Evidence classification:
  - Real records: {stats['real_synthetic_split_counts']['total']['real']}
  - Synthetic records: {stats['real_synthetic_split_counts']['total']['synthetic']} (train split only)

## Annotation Semantics
- YOLO Class 0 = construction safety hardhat worn on a head.
- YOLO Class 1 = visible human head without construction hardhat.
- Labels never represent whole person; detached objects must not become class 1 head.
- Empty labels represent coordinator-reviewed background negatives, not evidence of head subtype.
- This exporter cannot infer object subtype or improve annotation; accepted review status
  denotes coordinator-approved conversion, not independent human ground-truth review.
- Missing / unreviewed subtypes are unknown, not negative evidence (Missing/unreviewed is unknown not fabricated0 performance).
- Missing required subtypes in this export: {missing_text}

## Notice
This exporter checks format and provenance; no measured model quality or independent human annotation is implied.
"""
        with open(output_dir / "README.md", "w", encoding="utf-8") as f:
            f.write(readme_text)

        # Final post-flight integrity verification: hashes and counts must match
        for rec in processed_records:
            chk_img = output_dir / rec["rel_output_image"]
            chk_lbl = output_dir / rec["rel_output_label"]
            if not chk_img.is_file() or not chk_lbl.is_file():
                raise RuntimeError(f"Post-flight failure: missing exported file for record '{rec['id']}'")
            if hashlib.sha256(chk_img.read_bytes()).hexdigest() != rec["image_sha256"]:
                raise RuntimeError(f"Post-flight failure: final hash mismatch on image '{chk_img}'")
            if hashlib.sha256(chk_lbl.read_bytes()).hexdigest() != rec["label_sha256"]:
                raise RuntimeError(f"Post-flight failure: final hash mismatch on label '{chk_lbl}'")

        for req_meta in (
            output_dir / "data.yaml",
            reports_dir / "split_manifest.csv",
            reports_dir / "image_inventory.csv",
            output_dir / "statistics.json",
            output_dir / "provenance.json",
            output_dir / "README.md",
        ):
            if not req_meta.is_file():
                raise RuntimeError(f"Post-flight failure: missing metadata file '{req_meta}'")

    except Exception as err:
        # If any build failure occurs, leave a clear FAILED.json if output_dir exists
        if output_dir.exists():
            try:
                failure_payload = {
                    "status": "FAILED",
                    "error_message": str(err),
                    "error_type": err.__class__.__name__,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "traceback": traceback.format_exc(),
                }
                with open(output_dir / "FAILED.json", "w", encoding="utf-8") as f:
                    json.dump(failure_payload, f, indent=2)
            except Exception:
                pass
        raise


def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reviewed headwear dataset exporter and integrity validator."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to the input manifest JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Target export directory (required unless --check-only).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run preflight checks only; perform no writes or mutations.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_arguments(argv)
    manifest_path = args.manifest.resolve()

    if not manifest_path.is_file():
        sys.stderr.write(f"Error: manifest file not found: '{manifest_path}'\n")
        return 1

    if not args.check_only and args.output is None:
        sys.stderr.write("Error: --output PATH is required when --check-only is not specified.\n")
        return 1

    output_dir: Optional[Path] = None
    if args.output is not None:
        output_dir = args.output.resolve()
        check_ancestor_constraint(output_dir, manifest_path, "manifest file")
        if not args.check_only and output_dir.exists():
            sys.stderr.write(
                f"Error: output folder already exists: '{output_dir}'. Must not exist prior to build.\n"
            )
            return 1

    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
        manifest_data = json.loads(manifest_text)
    except Exception as err:
        sys.stderr.write(f"Error reading/parsing manifest JSON '{manifest_path}': {err}\n")
        return 1

    try:
        # Preflight EVERY record before any output mutation
        processed_records = preflight_records(manifest_data, manifest_path, output_dir)
    except ValidationError as err:
        sys.stderr.write(f"Preflight validation failed: {err}\n")
        return 1
    except Exception as err:
        sys.stderr.write(f"Unexpected error during preflight: {err}\n")
        traceback.print_exc()
        return 1

    if args.check_only:
        # Check-only mode: perform zero writes, output folder must not be mutated
        stats = generate_statistics(processed_records)
        print("Preflight integrity check PASSED.")
        print(f"Validated {len(processed_records)} records across splits:")
        for split in ("train", "val", "test"):
            print(f"  - {split}: {stats['split_counts'][split]} images")
        print(f"Total hat objects (0): {stats['object_counts']['total']['hat']}")
        print(f"Total person head objects (1): {stats['object_counts']['total']['person']}")
        print(f"Real records: {stats['real_synthetic_split_counts']['total']['real']}")
        print(f"Synthetic records: {stats['real_synthetic_split_counts']['total']['synthetic']}")
        return 0

    assert output_dir is not None
    try:
        execute_build(manifest_data, manifest_path, output_dir, processed_records)
    except Exception as err:
        sys.stderr.write(f"Build failed: {err}\n")
        return 1

    print(f"Build completed successfully. Exported {len(processed_records)} records to '{output_dir}'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
