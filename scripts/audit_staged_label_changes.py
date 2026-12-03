#!/usr/bin/env python3
"""audit_staged_label_changes.py - Audit staged label changes without accepting data.

Governance audit artifact generation CLI: verifies staged label changes against
source checksums, YOLO format specifications, and change arithmetic without
mutating source datasets, images, labels, or manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

CLASS_MAP: Dict[int, str] = {
    0: "hat",
    1: "person",
}

BBOX_TOLERANCE: float = 1e-8
CHUNK_SIZE: int = 65536


def compute_sha256(path: Path) -> str:
    """Calculate SHA-256 checksum of a file in 64KB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest().lower()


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
    return hashlib.sha256(serialized).hexdigest().lower()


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
        raise ValueError(
            f"{description} resolved path is a symlink (refusing symlink input): {resolved}"
        )
    if not resolved.is_file():
        raise ValueError(f"{description} resolved path must be a regular file: {resolved}")
    return resolved


def resolve_record_path(raw_path: Union[str, Path], base_dir: Path) -> Path:
    """Resolve a record path relative to base directory or CWD without mutating."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    candidate = base_dir / p
    if candidate.exists():
        return candidate
    if p.exists():
        return p
    return candidate


def parse_and_validate_yolo_label(
    label_path: Path,
    staged_boxes_count: int,
    context_desc: str,
) -> List[Tuple[int, float, float, float, float]]:
    """Parse and validate YOLO label file against geometric and class constraints."""
    with open(label_path, "r", encoding="utf-8") as f:
        content = f.read()

    lines = content.splitlines()
    parsed_rows: List[Tuple[int, float, float, float, float]] = []

    for line_idx, raw_line in enumerate(lines, 1):
        line = raw_line.strip()
        if not line:
            continue

        tokens = line.split()
        if len(tokens) != 5:
            raise ValueError(
                f"{context_desc} line {line_idx} malformed: expected exactly 5 fields, "
                f"got {len(tokens)}: {raw_line!r}."
            )

        # Parse class ID
        try:
            cid_float = float(tokens[0])
        except ValueError as exc:
            raise ValueError(
                f"{context_desc} line {line_idx} invalid class token {tokens[0]!r}: not numeric."
            ) from exc

        if not cid_float.is_integer() or int(cid_float) not in (0, 1):
            raise ValueError(
                f"{context_desc} line {line_idx} class ID must be integral 0 or 1, "
                f"got {tokens[0]!r}."
            )
        cid = int(cid_float)

        # Parse coordinates
        try:
            cx = float(tokens[1])
            cy = float(tokens[2])
            w = float(tokens[3])
            h = float(tokens[4])
        except ValueError as exc:
            raise ValueError(
                f"{context_desc} line {line_idx} coordinates must be numeric: {raw_line!r}."
            ) from exc

        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(w) and math.isfinite(h)):
            raise ValueError(
                f"{context_desc} line {line_idx} coordinates must be finite, "
                f"got cx={cx}, cy={cy}, w={w}, h={h}."
            )

        if w <= 0.0 or h <= 0.0:
            raise ValueError(
                f"{context_desc} line {line_idx} box width and height must be positive, "
                f"got w={w}, h={h}."
            )

        # Bbox extents check
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0

        if (
            x1 < -BBOX_TOLERANCE
            or y1 < -BBOX_TOLERANCE
            or x2 > 1.0 + BBOX_TOLERANCE
            or y2 > 1.0 + BBOX_TOLERANCE
        ):
            raise ValueError(
                f"{context_desc} line {line_idx} bbox extents exceed image bounds [0, 1]: "
                f"[{x1}, {y1}, {x2}, {y2}] (tolerance {BBOX_TOLERANCE})."
            )

        if (
            cx < -BBOX_TOLERANCE
            or cx > 1.0 + BBOX_TOLERANCE
            or cy < -BBOX_TOLERANCE
            or cy > 1.0 + BBOX_TOLERANCE
        ):
            raise ValueError(
                f"{context_desc} line {line_idx} bbox center exceeds image bounds [0, 1]: "
                f"cx={cx}, cy={cy} (tolerance {BBOX_TOLERANCE})."
            )

        parsed_rows.append((cid, cx, cy, w, h))

    # Empty labels rule: allowed only when staged_boxes_count is zero
    if len(parsed_rows) == 0 and staged_boxes_count != 0:
        raise ValueError(
            f"{context_desc} is empty, but staged_boxes_count is {staged_boxes_count} (must be 0)."
        )
    if len(parsed_rows) != 0 and staged_boxes_count == 0:
        raise ValueError(
            f"{context_desc} has {len(parsed_rows)} rows, but staged_boxes_count is 0."
        )
    if len(parsed_rows) != staged_boxes_count:
        raise ValueError(
            f"{context_desc} parsed YOLO row count ({len(parsed_rows)}) does not match "
            f"staged_boxes_count ({staged_boxes_count})."
        )

    return parsed_rows


def audit_record(
    rec: Any,
    idx: int,
    manifest_dir: Path,
    seen_ids: Set[str],
) -> Dict[str, Any]:
    """Audit an individual staging record fail-closed."""
    if not isinstance(rec, dict):
        raise TypeError(
            f"Record at index {idx} must be a JSON object, got {type(rec).__name__}."
        )

    # 1. Required fields presence check
    required_fields = (
        "id",
        "source_image_sha256",
        "source_label_sha256",
        "source_mapped_boxes_sha256",
        "staged_label",
        "staged_label_sha256",
        "source_boxes_count",
        "staged_boxes_count",
        "staged_boxes",
        "changes",
        "accepted",
        "imported",
        "project_split",
    )
    for field in required_fields:
        if field not in rec:
            raise ValueError(f"Record at index {idx} missing required field '{field}'.")

    # 2. Validate id
    rec_id = rec["id"]
    if not is_safe_id(rec_id):
        raise ValueError(
            f"Record at index {idx} has invalid or unsafe 'id': {rec_id!r}."
        )
    if rec_id in seen_ids:
        raise ValueError(f"Duplicate record id '{rec_id}' at index {idx}.")
    seen_ids.add(rec_id)

    # 3. Validate hex SHA-256 strings
    for h_field in (
        "source_image_sha256",
        "source_label_sha256",
        "source_mapped_boxes_sha256",
        "staged_label_sha256",
    ):
        h_val = rec[h_field]
        if not is_hex_sha256(h_val):
            raise ValueError(
                f"Record '{rec_id}' '{h_field}' must be a 64-character hex string, got {h_val!r}."
            )

    # If source_mapped_boxes is present, check SHA
    if "source_mapped_boxes" in rec:
        expected_smb_sha = compute_mapped_boxes_sha256(rec["source_mapped_boxes"])
        if rec["source_mapped_boxes_sha256"].lower() != expected_smb_sha:
            raise ValueError(
                f"Record '{rec_id}' source_mapped_boxes_sha256 mismatch: "
                f"expected {expected_smb_sha}, got {rec['source_mapped_boxes_sha256']}."
            )

    # 4. Require booleans explicitly false and project_split explicitly null
    if rec["accepted"] is not False or not isinstance(rec["accepted"], bool):
        raise ValueError(
            f"Record '{rec_id}' 'accepted' must be explicitly boolean False, got {rec['accepted']!r}."
        )
    if rec["imported"] is not False or not isinstance(rec["imported"], bool):
        raise ValueError(
            f"Record '{rec_id}' 'imported' must be explicitly boolean False, got {rec['imported']!r}."
        )
    if rec["project_split"] is not None:
        raise ValueError(
            f"Record '{rec_id}' 'project_split' must be explicitly null, got {rec['project_split']!r}."
        )

    # 5. Counts validation
    src_count = rec["source_boxes_count"]
    if not isinstance(src_count, int) or isinstance(src_count, bool) or src_count < 0:
        raise ValueError(
            f"Record '{rec_id}' 'source_boxes_count' must be a nonnegative integer, got {src_count!r}."
        )

    stg_count = rec["staged_boxes_count"]
    if not isinstance(stg_count, int) or isinstance(stg_count, bool) or stg_count < 0:
        raise ValueError(
            f"Record '{rec_id}' 'staged_boxes_count' must be a nonnegative integer, got {stg_count!r}."
        )

    # 6. Changes validation
    changes = rec["changes"]
    if not isinstance(changes, dict):
        raise TypeError(
            f"Record '{rec_id}' 'changes' must be a JSON object, got {type(changes).__name__}."
        )

    for ch_field in ("added_heads", "duplicates_removed", "class_changes"):
        if ch_field not in changes:
            raise ValueError(
                f"Record '{rec_id}' changes missing required field '{ch_field}'."
            )
        ch_val = changes[ch_field]
        if not isinstance(ch_val, int) or isinstance(ch_val, bool) or ch_val < 0:
            raise ValueError(
                f"Record '{rec_id}' changes '{ch_field}' must be a nonnegative integer, got {ch_val!r}."
            )

    added_heads = changes["added_heads"]
    dups_removed = changes["duplicates_removed"]
    class_changes = changes["class_changes"]

    expected_final_count = src_count + added_heads - dups_removed
    if stg_count != expected_final_count:
        raise ValueError(
            f"Record '{rec_id}' count arithmetic mismatch: "
            f"source_boxes_count ({src_count}) + added_heads ({added_heads}) "
            f"- duplicates_removed ({dups_removed}) = {expected_final_count}, "
            f"but staged_boxes_count is {stg_count}."
        )

    max_possible_class_changes = min(src_count, stg_count)
    if class_changes > max_possible_class_changes:
        raise ValueError(
            f"Record '{rec_id}' class_changes ({class_changes}) exceeds "
            f"min(source_count={src_count}, staged_count={stg_count})={max_possible_class_changes}."
        )

    # 7. Validate staged_label file and SHA-256
    raw_staged_label = rec["staged_label"]
    if not isinstance(raw_staged_label, (str, Path)) or not str(raw_staged_label).strip():
        raise ValueError(
            f"Record '{rec_id}' 'staged_label' must be a non-empty path string."
        )
    staged_label_path = resolve_record_path(Path(raw_staged_label), manifest_dir)
    validated_staged_path = validate_input_file(
        staged_label_path, f"Record '{rec_id}' staged_label"
    )

    actual_staged_sha = compute_sha256(validated_staged_path)
    declared_staged_sha = rec["staged_label_sha256"].lower()
    if actual_staged_sha != declared_staged_sha:
        raise ValueError(
            f"Record '{rec_id}' staged_label SHA-256 mismatch: "
            f"declared {declared_staged_sha!r}, actual {actual_staged_sha!r}."
        )

    # 8. Parse YOLO rows from staged label file
    parsed_rows = parse_and_validate_yolo_label(
        validated_staged_path, stg_count, f"Record '{rec_id}' staged_label"
    )

    # 9. Validate staged_boxes array against parsed rows
    staged_boxes = rec["staged_boxes"]
    if not isinstance(staged_boxes, list):
        raise TypeError(
            f"Record '{rec_id}' 'staged_boxes' must be a list, got {type(staged_boxes).__name__}."
        )
    if len(staged_boxes) != stg_count:
        raise ValueError(
            f"Record '{rec_id}' staged_boxes length ({len(staged_boxes)}) != "
            f"staged_boxes_count ({stg_count})."
        )

    for b_idx, sbox in enumerate(staged_boxes):
        if not isinstance(sbox, dict):
            raise TypeError(
                f"Record '{rec_id}' staged_boxes[{b_idx}] must be a dict, got {type(sbox).__name__}."
            )
        for req_key in ("class_id", "name", "bbox"):
            if req_key not in sbox:
                raise ValueError(
                    f"Record '{rec_id}' staged_boxes[{b_idx}] missing required field '{req_key}'."
                )

        s_cid = sbox["class_id"]
        if not isinstance(s_cid, int) or isinstance(s_cid, bool) or s_cid not in (0, 1):
            raise ValueError(
                f"Record '{rec_id}' staged_boxes[{b_idx}] class_id must be 0 or 1, got {s_cid!r}."
            )

        s_name = sbox["name"]
        expected_name = CLASS_MAP[s_cid]
        if s_name != expected_name:
            raise ValueError(
                f"Record '{rec_id}' staged_boxes[{b_idx}] name {s_name!r} does not match "
                f"class_id {s_cid} ({expected_name!r})."
            )

        s_bbox = sbox["bbox"]
        if not isinstance(s_bbox, (list, tuple)) or len(s_bbox) != 4:
            raise ValueError(
                f"Record '{rec_id}' staged_boxes[{b_idx}] bbox must be list/tuple of 4 numbers."
            )

        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in s_bbox
        ):
            raise ValueError(
                f"Record '{rec_id}' staged_boxes[{b_idx}] bbox coordinates must be finite numbers."
            )

        scx, scy, sw, sh = float(s_bbox[0]), float(s_bbox[1]), float(s_bbox[2]), float(s_bbox[3])
        if sw <= 0.0 or sh <= 0.0:
            raise ValueError(
                f"Record '{rec_id}' staged_boxes[{b_idx}] bbox width and height must be positive, "
                f"got w={sw}, h={sh}."
            )

        sx1 = scx - sw / 2.0
        sy1 = scy - sh / 2.0
        sx2 = scx + sw / 2.0
        sy2 = scy + sh / 2.0

        if (
            sx1 < -BBOX_TOLERANCE
            or sy1 < -BBOX_TOLERANCE
            or sx2 > 1.0 + BBOX_TOLERANCE
            or sy2 > 1.0 + BBOX_TOLERANCE
        ):
            raise ValueError(
                f"Record '{rec_id}' staged_boxes[{b_idx}] extents exceed image bounds [0, 1]: "
                f"[{sx1}, {sy1}, {sx2}, {sy2}] (tolerance {BBOX_TOLERANCE})."
            )

        if (
            scx < -BBOX_TOLERANCE
            or scx > 1.0 + BBOX_TOLERANCE
            or scy < -BBOX_TOLERANCE
            or scy > 1.0 + BBOX_TOLERANCE
        ):
            raise ValueError(
                f"Record '{rec_id}' staged_boxes[{b_idx}] center exceeds image bounds [0, 1]: "
                f"cx={scx}, cy={scy} (tolerance {BBOX_TOLERANCE})."
            )

        # Match with parsed YOLO row
        p_cid, p_cx, p_cy, p_w, p_h = parsed_rows[b_idx]
        if s_cid != p_cid:
            raise ValueError(
                f"Record '{rec_id}' box {b_idx} class_id mismatch: staged_boxes has {s_cid}, "
                f"parsed YOLO row has {p_cid}."
            )

        if (
            abs(scx - p_cx) > BBOX_TOLERANCE
            or abs(scy - p_cy) > BBOX_TOLERANCE
            or abs(sw - p_w) > BBOX_TOLERANCE
            or abs(sh - p_h) > BBOX_TOLERANCE
        ):
            raise ValueError(
                f"Record '{rec_id}' box {b_idx} coordinates mismatch with parsed YOLO row: "
                f"staged_boxes has [{scx}, {scy}, {sw}, {sh}], "
                f"parsed row has [{p_cx}, {p_cy}, {p_w}, {p_h}] (tolerance {BBOX_TOLERANCE})."
            )

    # 10. Optional source_image and source_label verification
    source_image_verified = False
    source_label_verified = False

    if "source_image" in rec and rec["source_image"] is not None:
        raw_s_img = rec["source_image"]
        if not isinstance(raw_s_img, (str, Path)) or not str(raw_s_img).strip():
            raise ValueError(
                f"Record '{rec_id}' 'source_image' must be a non-empty path string."
            )
        s_img_path = resolve_record_path(Path(raw_s_img), manifest_dir)
        validated_s_img = validate_input_file(
            s_img_path, f"Record '{rec_id}' source_image"
        )
        actual_img_sha = compute_sha256(validated_s_img)
        declared_img_sha = rec["source_image_sha256"].lower()
        if actual_img_sha != declared_img_sha:
            raise ValueError(
                f"Record '{rec_id}' source_image SHA-256 mismatch: "
                f"declared {declared_img_sha!r}, actual {actual_img_sha!r}."
            )
        source_image_verified = True

    if "source_label" in rec and rec["source_label"] is not None:
        raw_s_lbl = rec["source_label"]
        if not isinstance(raw_s_lbl, (str, Path)) or not str(raw_s_lbl).strip():
            raise ValueError(
                f"Record '{rec_id}' 'source_label' must be a non-empty path string."
            )
        s_lbl_path = resolve_record_path(Path(raw_s_lbl), manifest_dir)
        validated_s_lbl = validate_input_file(
            s_lbl_path, f"Record '{rec_id}' source_label"
        )
        actual_lbl_sha = compute_sha256(validated_s_lbl)
        declared_lbl_sha = rec["source_label_sha256"].lower()
        if actual_lbl_sha != declared_lbl_sha:
            raise ValueError(
                f"Record '{rec_id}' source_label SHA-256 mismatch: "
                f"declared {declared_lbl_sha!r}, actual {actual_lbl_sha!r}."
            )

        with open(validated_s_lbl, "r", encoding="utf-8") as lf:
            source_lbl_lines = [ln.strip() for ln in lf.readlines() if ln.strip()]
        if len(source_lbl_lines) != src_count:
            raise ValueError(
                f"Record '{rec_id}' source_label row count ({len(source_lbl_lines)}) "
                f"does not match source_boxes_count ({src_count})."
            )
        source_label_verified = True

    # Both must be provided and verified for source_file_hashes_verified to be True
    source_file_hashes_verified = source_image_verified and source_label_verified

    audited_entry: Dict[str, Any] = {
        "id": rec_id,
        "source_image_sha256": rec["source_image_sha256"],
        "source_label_sha256": rec["source_label_sha256"],
        "source_mapped_boxes_sha256": rec["source_mapped_boxes_sha256"],
        "staged_label": str(rec["staged_label"]),
        "staged_label_sha256": rec["staged_label_sha256"],
        "source_boxes_count": src_count,
        "staged_boxes_count": stg_count,
        "staged_boxes": staged_boxes,
        "changes": {
            "added_heads": added_heads,
            "duplicates_removed": dups_removed,
            "class_changes": class_changes,
        },
        "accepted": False,
        "imported": False,
        "project_split": None,
        "source_image_verified": source_image_verified,
        "source_label_verified": source_label_verified,
        "source_file_hashes_verified": source_file_hashes_verified,
        "audit_passed": True,
    }
    if "source_image" in rec and rec["source_image"] is not None:
        audited_entry["source_image"] = str(rec["source_image"])
    if "source_label" in rec and rec["source_label"] is not None:
        audited_entry["source_label"] = str(rec["source_label"])

    return audited_entry


def audit_staged_label_changes(
    manifest_path: Path,
    output_path: Path,
) -> Dict[str, Any]:
    """Audit staging manifest records atomically and write report to output_path."""
    resolved_output = output_path.resolve()
    if output_path.exists() or resolved_output.exists():
        raise FileExistsError(
            f"Output file already exists (refusing overwrite): {output_path}"
        )

    resolved_manifest = validate_input_file(manifest_path, "Manifest file")
    manifest_sha256 = compute_sha256(resolved_manifest)
    manifest_dir = resolved_manifest.parent

    with open(resolved_manifest, "r", encoding="utf-8") as f:
        manifest_text = f.read()

    # Parse JSON array or wrapped object or JSONL
    try:
        manifest_raw = json.loads(manifest_text)
        if isinstance(manifest_raw, list):
            raw_records = manifest_raw
        elif (
            isinstance(manifest_raw, dict)
            and "records" in manifest_raw
            and isinstance(manifest_raw["records"], list)
        ):
            raw_records = manifest_raw["records"]
        else:
            raise ValueError(
                f"Manifest root must be an array of staging records, got {type(manifest_raw).__name__}."
            )
    except json.JSONDecodeError as exc:
        lines = [line.strip() for line in manifest_text.splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"Manifest file is empty: {resolved_manifest}") from exc
        try:
            raw_records = [json.loads(line) for line in lines]
        except Exception as jsonl_exc:
            raise ValueError(
                f"Failed to parse manifest as JSON or JSONL: {exc}"
            ) from jsonl_exc

    seen_ids: Set[str] = set()
    audited_records: List[Dict[str, Any]] = []

    for idx, raw_rec in enumerate(raw_records):
        audited = audit_record(
            rec=raw_rec,
            idx=idx,
            manifest_dir=manifest_dir,
            seen_ids=seen_ids,
        )
        audited_records.append(audited)

    # Sort deterministically by id
    sorted_records = sorted(audited_records, key=lambda r: r["id"])

    all_source_verified = (
        len(sorted_records) > 0
        and all(r["source_file_hashes_verified"] for r in sorted_records)
    )

    total_source_boxes = sum(r["source_boxes_count"] for r in sorted_records)
    total_staged_boxes = sum(r["staged_boxes_count"] for r in sorted_records)
    total_added_heads = sum(r["changes"]["added_heads"] for r in sorted_records)
    total_dups_removed = sum(r["changes"]["duplicates_removed"] for r in sorted_records)
    total_class_changes = sum(r["changes"]["class_changes"] for r in sorted_records)
    source_verified_count = sum(
        1 for r in sorted_records if r["source_file_hashes_verified"]
    )

    report: Dict[str, Any] = {
        "status": "STAGED_LABEL_AUDIT_ONLY",
        "accepted": 0,
        "imported": 0,
        "splits_assigned": 0,
        "source_file_hashes_verified": all_source_verified,
        "totals": {
            "records": len(sorted_records),
            "source_boxes": total_source_boxes,
            "staged_boxes": total_staged_boxes,
            "added_heads": total_added_heads,
            "duplicates_removed": total_dups_removed,
            "class_changes": total_class_changes,
            "source_file_hashes_verified_count": source_verified_count,
            "source_file_hashes_verified": all_source_verified,
        },
        "input_provenance": {
            "manifest_path": str(resolved_manifest),
            "manifest_sha256": manifest_sha256,
        },
        "manifest_path": str(resolved_manifest),
        "manifest_sha256": manifest_sha256,
        "records": sorted_records,
    }

    # Atomic output write
    staging_file = resolved_output.parent / f"{resolved_output.name}.staging.{os.getpid()}"
    try:
        staging_file.parent.mkdir(parents=True, exist_ok=True)
        with open(staging_file, "w", encoding="utf-8") as out_f:
            json.dump(report, out_f, indent=2, ensure_ascii=False)
            out_f.write("\n")

        if output_path.exists() or resolved_output.exists():
            raise FileExistsError(
                f"Output file appeared during audit (refusing overwrite): {resolved_output}"
            )
        os.replace(staging_file, resolved_output)
    finally:
        if staging_file.exists():
            try:
                staging_file.unlink()
            except OSError:
                pass

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Audit staged label changes without accepting data."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to staging records manifest (JSON or JSONL).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to output JSON audit report (must not exist).",
    )
    args = parser.parse_args(argv)

    try:
        audit_staged_label_changes(manifest_path=args.manifest, output_path=args.output)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
