#!/usr/bin/env python3
"""Prepare a new semantic dataset revision candidate with explicit reviewed class corrections.

Applies AI-coordinator visual reviewed class corrections to Train labels while:
- Preserving all original image identities, image bytes, counts, and splits.
- Enforcing Class 0 as industrial construction hardhat on human head, Class 1 as head without hardhat.
- Rejecting any modifications to Val or Test splits (Val/Test copied byte-for-byte).
- Materializing images via hardlink (os.link) when same-volume, fallback to copy2.
- Writing independent label files (never hardlinked), preserving exact whitespace and bbox tokens.
- Generating manifest.json, data.yaml, statistics.json, review-changes.json, and revision-summary.json.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

HEX_64_REGEX = re.compile(r"^[0-9a-fA-F]{64}$")
SAFE_ID_REGEX = re.compile(r"^[A-Za-z0-9_-]+$")
VALID_SPLITS = ("train", "val", "test")
# Documented tolerance 1e-6 for normalized boundary rounding only
EPS = 1e-6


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


def check_no_symlinks(path: Path, context: str) -> None:
    """Ensure path and none of its intermediate ancestors are symlinks or junctions."""
    try:
        curr: Path | None = path if path.is_absolute() else path.absolute()
    except Exception:
        curr = path

    visited: set[Path] = set()
    while curr is not None and curr not in visited:
        visited.add(curr)
        if is_symlink_or_junction(curr):
            raise ValueError(f"Symlink or junction disallowed in {context}: '{curr}'")
        parent = curr.parent
        if parent == curr:
            break
        curr = parent


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def validate_sha256_hex(val: Any, field_name: str) -> str:
    """Validate 64-character hexadecimal SHA-256 string."""
    if not isinstance(val, str) or not HEX_64_REGEX.fullmatch(val):
        raise ValueError(f"Invalid 64-character SHA-256 hex string for {field_name}: {val!r}")
    return val.lower()


def validate_id_token(val: Any, context: str) -> str:
    """Validate identifier token matching ^[A-Za-z0-9_-]+$."""
    if not isinstance(val, str) or not val:
        raise ValueError(f"Invalid id {val!r} in {context}: must be non-empty string")
    if not SAFE_ID_REGEX.fullmatch(val):
        raise ValueError(f"Invalid id {val!r} in {context}: must match regex ^[A-Za-z0-9_-]+$")
    return val


def resolve_bounded_path(base: Path, rel: str | Path, expected_prefix: str | None = None) -> Path:
    """Resolve a relative path strictly inside base directory, rejecting traversal and symlinks."""
    if not isinstance(rel, (str, Path)):
        raise TypeError(f"rel must be str or Path, got {type(rel)!r}")
    rel_str = str(rel).strip().replace("\\", "/")
    if not rel_str:
        raise ValueError("Empty relative path rejected")
    if rel_str.startswith("/"):
        raise ValueError(f"Anchored path rejected: {rel_str}")
    p = Path(rel_str)
    if p.is_absolute() or bool(p.drive) or bool(p.root):
        raise ValueError(f"Absolute path rejected: {rel_str}")
    if any(part == ".." for part in p.parts):
        raise ValueError(f"Path traversal detected: {rel_str}")

    if expected_prefix:
        norm_prefix = expected_prefix.strip("/").lower()
        if not rel_str.lower().startswith(norm_prefix + "/"):
            raise ValueError(f"Path '{rel_str}' does not start with expected prefix '{expected_prefix}'")

    b = base.resolve()
    target = (b / p).resolve()
    try:
        target.relative_to(b)
    except ValueError as exc:
        raise ValueError(f"Path traversal detected: {rel_str} escapes {base}") from exc

    check_no_symlinks(target, f"relative path {rel_str}")
    return target


def validate_output_directory(
    output_arg: str | Path,
    source_dir: Path,
    root: Path | None = None,
) -> Path:
    """Validate that output directory is a new, strict descendant of root/datasets and does not collide with source."""
    base_root = (Path.cwd() if root is None else Path(root)).resolve()
    datasets_root = (base_root / "datasets").resolve()

    p = Path(output_arg)
    out_dir = (base_root / p).resolve() if not p.is_absolute() else p.resolve()

    check_no_symlinks(out_dir, "output directory")

    try:
        rel = out_dir.relative_to(datasets_root)
    except ValueError as exc:
        raise ValueError(
            f"--output must be located under 'datasets' directory ({datasets_root}): got {out_dir}"
        ) from exc

    if rel == Path(".") or not str(rel):
        raise ValueError(
            f"--output must be a subdirectory under datasets, not datasets directory itself ({datasets_root})"
        )

    src_resolved = source_dir.resolve()
    if out_dir == src_resolved:
        raise ValueError(f"Output path cannot be the same as source dataset path: {out_dir}")

    is_ancestor = False
    try:
        rel_anc = src_resolved.relative_to(out_dir)
        if rel_anc != Path("."):
            is_ancestor = True
    except ValueError:
        is_ancestor = False

    if is_ancestor:
        raise ValueError(f"Output path cannot be an ancestor of source dataset path: {out_dir}")

    is_inside = False
    try:
        rel_ins = out_dir.relative_to(src_resolved)
        if rel_ins != Path("."):
            is_inside = True
    except ValueError:
        is_inside = False

    if is_inside:
        raise ValueError(f"Output path cannot be inside source dataset path: {out_dir}")

    if out_dir.exists():
        raise FileExistsError(
            f"Output directory already exists, refusing to overwrite: {out_dir}"
        )

    return out_dir


def parse_and_validate_yolo_label(
    label_path: Path,
    expected_class_counts: dict[str, Any] | None = None,
) -> tuple[int, int, list[tuple[int, float, float, float, float]]]:
    """Parse and validate YOLO label file.

    Returns:
        (count_class_0, count_class_1, list_of_boxes)
    """
    check_no_symlinks(label_path, f"label file {label_path}")
    if not label_path.exists() or not label_path.is_file():
        raise ValueError(f"Label file not found: {label_path}")

    raw_text = label_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()

    count_0 = 0
    count_1 = 0
    boxes: list[tuple[int, float, float, float, float]] = []

    for line_idx, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            raise ValueError(f"Invalid blank row at line {line_idx} in {label_path}")

        fields = line.split()
        if len(fields) != 5:
            raise ValueError(
                f"Invalid YOLO row at line {line_idx} in {label_path}: expected exactly 5 fields, got {len(fields)}"
            )

        try:
            cls_f = float(fields[0])
            cx = float(fields[1])
            cy = float(fields[2])
            w = float(fields[3])
            h = float(fields[4])
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Non-numeric coordinate at line {line_idx} in {label_path}: {line!r}"
            ) from exc

        if not (math.isfinite(cls_f) and math.isfinite(cx) and math.isfinite(cy) and math.isfinite(w) and math.isfinite(h)):
            raise ValueError(f"Non-finite coordinate at line {line_idx} in {label_path}")

        if cls_f not in (0.0, 1.0) or int(cls_f) != cls_f:
            raise ValueError(f"Invalid class {fields[0]!r} at line {line_idx} in {label_path}: must be 0 or 1")

        cls_int = int(cls_f)
        if cls_int == 0:
            count_0 += 1
        else:
            count_1 += 1

        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"Non-positive box dimension (w={w}, h={h}) at line {line_idx} in {label_path}")

        if not (-EPS <= cx <= 1.0 + EPS and -EPS <= cy <= 1.0 + EPS):
            raise ValueError(f"Box center ({cx}, {cy}) outside [0, 1] at line {line_idx} in {label_path}")

        x1 = cx - w / 2.0
        x2 = cx + w / 2.0
        y1 = cy - h / 2.0
        y2 = cy + h / 2.0

        if x1 < -EPS or x2 > 1.0 + EPS or y1 < -EPS or y2 > 1.0 + EPS:
            raise ValueError(
                f"Box bounds [{x1}, {y1}, {x2}, {y2}] extend outside [0, 1] at line {line_idx} in {label_path}"
            )

        boxes.append((cls_int, cx, cy, w, h))

    if expected_class_counts is not None:
        exp_0 = int(expected_class_counts.get("0", 0))
        exp_1 = int(expected_class_counts.get("1", 0))
        if count_0 != exp_0 or count_1 != exp_1:
            raise ValueError(
                f"Class count mismatch in {label_path}: declared {{\"0\": {exp_0}, \"1\": {exp_1}}}, actual {{\"0\": {count_0}, \"1\": {count_1}}}"
            )

    return count_0, count_1, boxes


def apply_changes_to_label(
    label_path: Path,
    image_changes: list[dict[str, Any]],
) -> tuple[str, str, int, int]:
    """Apply reviewed class changes to a label file without altering formatting or bboxes.

    Returns:
        (new_label_text, new_label_sha256, new_count_0, new_count_1)
    """
    with label_path.open("r", encoding="utf-8", newline="") as f:
        raw_text = f.read()
    raw_lines = raw_text.splitlines(keepends=True)

    sorted_changes = sorted(image_changes, key=lambda c: int(c["lineNumber"]))

    for ch in sorted_changes:
        line_num = int(ch["lineNumber"])
        if line_num < 1 or line_num > len(raw_lines):
            raise ValueError(
                f"lineNumber {line_num} out of range in {label_path} (total lines: {len(raw_lines)})"
            )

        raw_line = raw_lines[line_num - 1]
        if not raw_line.strip():
            raise ValueError(f"lineNumber {line_num} points to blank row in {label_path}")

        m = re.match(r"^(\s*)(\S+)(\s+.*)$", raw_line, flags=re.DOTALL)
        if not m:
            raise ValueError(f"Malformed YOLO line at line {line_num} in {label_path}: {raw_line!r}")

        leading_ws, old_class_tok, rest = m.groups()
        try:
            old_class_val = int(float(old_class_tok))
        except ValueError as exc:
            raise ValueError(f"Non-numeric class token {old_class_tok!r} in {label_path}") from exc

        expected_old = int(ch["expectedOldClass"])
        new_class = int(ch["newClass"])

        if old_class_val != expected_old:
            raise ValueError(
                f"Class mismatch in {label_path} at line {line_num}: expected {expected_old}, found {old_class_val}"
            )

        raw_lines[line_num - 1] = f"{leading_ws}{new_class}{rest}"

    new_text = "".join(raw_lines)
    new_sha = hashlib.sha256(new_text.encode("utf-8")).hexdigest().lower()

    count_0 = 0
    count_1 = 0
    for line_idx, line in enumerate(new_text.splitlines(), start=1):
        fields = line.strip().split()
        if len(fields) != 5:
            raise ValueError(f"Modified label resulted in invalid field count at line {line_idx}")
        cls_int = int(float(fields[0]))
        if cls_int == 0:
            count_0 += 1
        elif cls_int == 1:
            count_1 += 1
        else:
            raise ValueError(f"Modified label has invalid class {cls_int}")

    return new_text, new_sha, count_0, count_1


def materialize_image(src: Path, dst: Path) -> str:
    """Materialize image using os.link, falling back to shutil.copy2 on unsupported platforms/volumes.

    Returns:
        'hardlink' or 'copy2'
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "hardlink"
    except (OSError, PermissionError, NotImplementedError):
        shutil.copy2(src, dst)
        return "copy2"


def calculate_dataset_statistics(manifest_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate statistics records for train, val, test, and combined splits."""
    stats_list: list[dict[str, Any]] = []
    for split_name in ("train", "val", "test", "combined"):
        if split_name == "combined":
            recs = manifest_rows
        else:
            recs = [r for r in manifest_rows if r["split"] == split_name]

        hat_objs = sum(int(r["class_counts"].get("0", 0)) for r in recs)
        person_objs = sum(int(r["class_counts"].get("1", 0)) for r in recs)
        total_objs = hat_objs + person_objs
        with_hat = sum(1 for r in recs if int(r["class_counts"].get("0", 0)) > 0)
        with_person = sum(1 for r in recs if int(r["class_counts"].get("1", 0)) > 0)
        empty_imgs = sum(
            1
            for r in recs
            if int(r["class_counts"].get("0", 0)) == 0 and int(r["class_counts"].get("1", 0)) == 0
        )

        stats_list.append({
            "split": split_name,
            "images": len(recs),
            "hat_objects": hat_objs,
            "person_objects": person_objs,
            "total_objects": total_objs,
            "images_with_hat": with_hat,
            "images_with_person": with_person,
            "empty_images": empty_imgs,
        })
    return stats_list


def generate_data_yaml_text(dataset_dir: str | Path | None = None) -> str:
    """Produce data.yaml text for dataset candidate.

    If dataset_dir is provided, path points unambiguously to the output dataset directory
    with safe YAML path quoting. Otherwise defaults to '.' for backward compatibility.
    """
    if dataset_dir is None:
        path_str = "."
    else:
        path_obj = Path(dataset_dir).resolve()
        path_str = json.dumps(path_obj.as_posix(), ensure_ascii=False)

    return (
        f"path: {path_str}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: hat\n"
        "  1: person\n"
    )


def atomic_write_json(path: Path, value: Any, attempts: int = 40) -> None:
    """Safely write JSON file with atomic replace and retry on Windows PermissionError."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f".tmp.{os.getpid()}_{random.randint(1000, 9999)}")
    temp_path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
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


def atomic_write_text(path: Path, text: str, attempts: int = 40) -> None:
    """Safely write text file with atomic replace and retry on Windows PermissionError."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f".tmp.{os.getpid()}_{random.randint(1000, 9999)}")
    temp_path.write_text(text, encoding="utf-8", newline="")
    for attempt in range(attempts):
        try:
            os.replace(temp_path, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05)


def validate_review_patch(
    review_path: Path,
    expected_manifest_sha: str,
    manifest_by_id: dict[str, dict[str, Any]],
    image_shas: dict[str, str],
    label_shas: dict[str, str],
    label_paths: dict[str, Path],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], int, int]:
    """Validate review patch against manifest and source files.

    Returns:
        (review_data, changes_by_image, count_0_to_1, count_1_to_0)
    """
    check_no_symlinks(review_path, "review patch")
    if not review_path.exists() or not review_path.is_file():
        raise ValueError(f"Review patch file not found: {review_path}")

    try:
        review_data = json.loads(review_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse review patch JSON: {exc}") from exc

    if not isinstance(review_data, dict):
        raise ValueError("Review patch JSON root must be an object")

    if review_data.get("version") != 1:
        raise ValueError(f"Review patch version must be 1, got {review_data.get('version')!r}")

    patch_manifest_sha = validate_sha256_hex(
        review_data.get("sourceManifestSha256"), "sourceManifestSha256"
    )
    if patch_manifest_sha != expected_manifest_sha.lower():
        raise ValueError(
            f"sourceManifestSha256 mismatch: patch declared {patch_manifest_sha}, actual source manifest is {expected_manifest_sha}"
        )

    review_authority = review_data.get("reviewAuthority")
    if not isinstance(review_authority, str) or not review_authority.strip():
        raise ValueError("reviewAuthority is required and must be a non-empty string")

    review_state = review_data.get("reviewState")
    if review_state != "candidate":
        raise ValueError(f"reviewState must be 'candidate', got {review_state!r}")

    changes = review_data.get("changes")
    if not isinstance(changes, list):
        raise ValueError("Review patch 'changes' must be a list")

    required_fields = [
        "imageId",
        "lineNumber",
        "expectedOldClass",
        "newClass",
        "sourceImageSha256",
        "sourceLabelSha256",
        "reason",
        "reviewEvidence",
    ]

    seen_targets: set[tuple[str, int]] = set()
    count_0_to_1 = 0
    count_1_to_0 = 0
    changes_by_image: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    for idx, ch in enumerate(changes):
        if not isinstance(ch, dict):
            raise ValueError(f"Change record at index {idx} must be an object")

        for field in required_fields:
            if field not in ch or ch[field] is None:
                raise ValueError(f"Missing required change field '{field}' in change index {idx}")

        image_id = validate_id_token(ch["imageId"], f"change index {idx}")
        if image_id not in manifest_by_id:
            raise ValueError(f"Unknown imageId {image_id!r} in review patch at index {idx}")

        manifest_row = manifest_by_id[image_id]
        if manifest_row["split"] != "train":
            raise ValueError(
                f"Review change requested for {image_id} in split '{manifest_row['split']}': changes to Val/Test are strictly rejected"
            )

        line_number = ch["lineNumber"]
        if not isinstance(line_number, int) or line_number < 1:
            raise ValueError(f"Invalid lineNumber {line_number!r} at change index {idx}: must be positive integer")

        old_cls = ch["expectedOldClass"]
        new_cls = ch["newClass"]
        if old_cls not in (0, 1) or not isinstance(old_cls, int):
            raise ValueError(f"Invalid expectedOldClass {old_cls!r} at change index {idx}: must be 0 or 1")
        if new_cls not in (0, 1) or not isinstance(new_cls, int):
            raise ValueError(f"Invalid newClass {new_cls!r} at change index {idx}: must be 0 or 1")
        if old_cls == new_cls:
            raise ValueError(f"Same-class change rejected for {image_id}:{line_number} (expectedOldClass == newClass == {old_cls})")

        if old_cls == 0 and new_cls == 1:
            count_0_to_1 += 1
        elif old_cls == 1 and new_cls == 0:
            count_1_to_0 += 1

        target_key = (image_id, line_number)
        if target_key in seen_targets:
            raise ValueError(f"Duplicate change target for image {image_id} at lineNumber {line_number}")
        seen_targets.add(target_key)

        reason = ch["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Empty reason in change index {idx}")

        evidence = ch["reviewEvidence"]
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError(f"Empty reviewEvidence in change index {idx}")

        ch_img_sha = validate_sha256_hex(ch["sourceImageSha256"], f"sourceImageSha256 for {image_id}")
        if ch_img_sha != image_shas[image_id]:
            raise ValueError(
                f"sourceImageSha256 mismatch for {image_id}: patch declared {ch_img_sha}, actual is {image_shas[image_id]}"
            )

        ch_lbl_sha = validate_sha256_hex(ch["sourceLabelSha256"], f"sourceLabelSha256 for {image_id}")
        if ch_lbl_sha != label_shas[image_id]:
            raise ValueError(
                f"sourceLabelSha256 mismatch for {image_id}: patch declared {ch_lbl_sha}, actual is {label_shas[image_id]}"
            )

        lbl_path = label_paths[image_id]
        raw_lines = lbl_path.read_text(encoding="utf-8").splitlines()
        if line_number > len(raw_lines):
            raise ValueError(
                f"lineNumber {line_number} out of range for {image_id} (total lines: {len(raw_lines)})"
            )
        line = raw_lines[line_number - 1].strip()
        if not line:
            raise ValueError(f"lineNumber {line_number} points to a blank row in {image_id}")

        fields = line.split()
        if len(fields) != 5:
            raise ValueError(
                f"Invalid YOLO row at lineNumber {line_number} in {image_id}: expected 5 fields, got {len(fields)}"
            )
        try:
            current_cls = int(float(fields[0]))
        except ValueError as exc:
            raise ValueError(f"Non-numeric class at line {line_number} in {image_id}") from exc

        if current_cls != old_cls:
            raise ValueError(
                f"Class mismatch at {image_id}:{line_number}: patch expected old class {old_cls}, but actual label has {current_cls}"
            )

        changes_by_image[image_id].append(ch)

    return review_data, changes_by_image, count_0_to_1, count_1_to_0


def prepare_semantic_label_revision(
    dataset: str | Path,
    review: str | Path,
    output: str | Path,
    root: Path | None = None,
) -> dict[str, Any]:
    """Create a complete dataset candidate revision with visually reviewed class corrections."""
    base_root = (Path.cwd() if root is None else Path(root)).resolve()
    source_dir = (base_root / dataset).resolve() if not Path(dataset).is_absolute() else Path(dataset).resolve()
    review_path = (base_root / review).resolve() if not Path(review).is_absolute() else Path(review).resolve()

    check_no_symlinks(source_dir, "source dataset")
    if not source_dir.exists() or not source_dir.is_dir():
        raise ValueError(f"Source dataset directory not found: {source_dir}")

    # 1. Output directory pre-validation (validates containment and collision, but does NOT create out_dir yet)
    out_dir = validate_output_directory(output, source_dir, root=base_root)

    # 2. Source manifest preflight
    manifest_path = source_dir / "manifest.json"
    check_no_symlinks(manifest_path, "source manifest")
    if not manifest_path.exists() or not manifest_path.is_file():
        raise ValueError(f"Source manifest.json not found: {manifest_path}")

    manifest_bytes = manifest_path.read_bytes()
    source_manifest_sha = hashlib.sha256(manifest_bytes).hexdigest().lower()

    try:
        manifest_data = json.loads(manifest_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse source manifest.json as JSON: {exc}") from exc

    if not isinstance(manifest_data, list):
        raise ValueError("Source manifest.json must be a JSON list")
    if len(manifest_data) == 0:
        raise ValueError("Source manifest.json must not be empty")

    manifest_by_id: dict[str, dict[str, Any]] = {}
    image_paths: dict[str, Path] = {}
    label_paths: dict[str, Path] = {}
    image_shas: dict[str, str] = {}
    label_shas: dict[str, str] = {}
    seen_image_rels: set[str] = set()
    seen_label_rels: set[str] = set()

    for idx, row in enumerate(manifest_data):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {idx} must be an object")

        image_id = validate_id_token(row.get("id"), f"manifest row {idx}")
        if image_id in manifest_by_id:
            raise ValueError(f"Duplicate image id {image_id!r} in manifest row {idx}")
        manifest_by_id[image_id] = row

        split = row.get("split")
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r} in manifest row {idx}: must be one of {VALID_SPLITS}")

        img_rel = row.get("image")
        if not img_rel:
            raise ValueError(f"Missing image path in manifest row {idx}")
        if img_rel in seen_image_rels:
            raise ValueError(f"Duplicate image relative path {img_rel!r} in manifest row {idx}")
        seen_image_rels.add(img_rel)

        lbl_rel = row.get("label")
        if not lbl_rel:
            raise ValueError(f"Missing label path in manifest row {idx}")
        if lbl_rel in seen_label_rels:
            raise ValueError(f"Duplicate label relative path {lbl_rel!r} in manifest row {idx}")
        seen_label_rels.add(lbl_rel)

        resolved_img = resolve_bounded_path(source_dir, img_rel, expected_prefix=f"images/{split}")
        resolved_lbl = resolve_bounded_path(source_dir, lbl_rel, expected_prefix=f"labels/{split}")

        if not resolved_img.exists() or not resolved_img.is_file():
            raise ValueError(f"Image file missing on disk: {resolved_img}")
        if not resolved_lbl.exists() or not resolved_lbl.is_file():
            raise ValueError(f"Label file missing on disk: {resolved_lbl}")

        actual_img_sha = compute_file_sha256(resolved_img)
        actual_lbl_sha = compute_file_sha256(resolved_lbl)

        declared_img_sha = row.get("sha256")
        if declared_img_sha is not None:
            if validate_sha256_hex(declared_img_sha, f"declared sha256 for {image_id}") != actual_img_sha:
                raise ValueError(f"Image SHA256 mismatch for {image_id}")

        declared_lbl_sha = row.get("label_sha256")
        if declared_lbl_sha is not None:
            if validate_sha256_hex(declared_lbl_sha, f"declared label_sha256 for {image_id}") != actual_lbl_sha:
                raise ValueError(f"Label SHA256 mismatch for {image_id}")

        decl_w = row.get("width")
        decl_h = row.get("height")
        if decl_w is not None and decl_h is not None:
            if not isinstance(decl_w, (int, float)) or not isinstance(decl_h, (int, float)) or decl_w <= 0 or decl_h <= 0:
                raise ValueError(f"Invalid dimensions for {image_id}: w={decl_w}, h={decl_h}")
            try:
                with Image.open(resolved_img) as pil_im:
                    actual_w, actual_h = pil_im.size
                    if int(decl_w) != actual_w or int(decl_h) != actual_h:
                        raise ValueError(f"Image dimension mismatch for {image_id}: declared ({decl_w}, {decl_h}), actual ({actual_w}, {actual_h})")
            except Exception as exc:
                if "dimension mismatch" in str(exc):
                    raise
                pass

        declared_counts = row.get("class_counts")
        parse_and_validate_yolo_label(resolved_lbl, expected_class_counts=declared_counts)

        image_paths[image_id] = resolved_img
        label_paths[image_id] = resolved_lbl
        image_shas[image_id] = actual_img_sha
        label_shas[image_id] = actual_lbl_sha

    # 3. Review patch preflight
    review_bytes = review_path.read_bytes()
    review_patch_sha = hashlib.sha256(review_bytes).hexdigest().lower()

    review_data, changes_by_image, count_0_to_1, count_1_to_0 = validate_review_patch(
        review_path=review_path,
        expected_manifest_sha=source_manifest_sha,
        manifest_by_id=manifest_by_id,
        image_shas=image_shas,
        label_shas=label_shas,
        label_paths=label_paths,
    )

    # PREFLIGHT COMPLETE: All checks passed. Now create output directory safely.
    out_dir.mkdir(parents=True, exist_ok=False)

    for split in VALID_SPLITS:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 4. Materialize images
    hardlink_count = 0
    copy_count = 0
    for image_id, src_img in image_paths.items():
        row = manifest_by_id[image_id]
        dst_img = out_dir / row["image"]
        method = materialize_image(src_img, dst_img)
        if method == "hardlink":
            hardlink_count += 1
        else:
            copy_count += 1

        check_no_symlinks(dst_img, f"materialized image {dst_img}")
        if compute_file_sha256(dst_img) != image_shas[image_id]:
            raise ValueError(f"Materialized image bytes corrupted for {image_id}")

    materialization_method = "hardlink" if copy_count == 0 else ("copy2" if hardlink_count == 0 else "mixed")

    # 5. Materialize labels
    output_manifest_rows: list[dict[str, Any]] = []
    for row in manifest_data:
        image_id = row["id"]
        src_lbl = label_paths[image_id]
        dst_lbl = out_dir / row["label"]
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)

        if image_id in changes_by_image:
            new_text, new_lbl_sha, new_c0, new_c1 = apply_changes_to_label(
                src_lbl, changes_by_image[image_id]
            )
            dst_lbl.write_text(new_text, encoding="utf-8", newline="")
            check_no_symlinks(dst_lbl, f"destination label {dst_lbl}")

            new_row = copy.deepcopy(row)
            new_row["class_counts"] = {"0": new_c0, "1": new_c1}
            new_row["label_sha256"] = new_lbl_sha
            new_row["source_label_sha256"] = label_shas[image_id]
            new_row["review_patch_sha256"] = review_patch_sha
            new_row["semantic_review_state"] = "reviewed_train_candidate"
            new_row["reviewed_change_count"] = len(changes_by_image[image_id])
            output_manifest_rows.append(new_row)
        else:
            # Independent file copy, NEVER hardlink labels
            src_bytes = src_lbl.read_bytes()
            dst_lbl.write_bytes(src_bytes)
            check_no_symlinks(dst_lbl, f"destination label {dst_lbl}")
            if compute_file_sha256(dst_lbl) != label_shas[image_id]:
                raise ValueError(f"Copied label bytes corrupted for {image_id}")

            output_manifest_rows.append(copy.deepcopy(row))

    # 6. Verify source dataset remains untouched
    current_manifest_sha = compute_file_sha256(manifest_path)
    if current_manifest_sha != source_manifest_sha:
        raise ValueError("Source manifest was mutated during revision builder execution!")

    # 7. Verify Val and Test labels remain byte-identical
    for row in output_manifest_rows:
        if row["split"] in ("val", "test"):
            dest_lbl = out_dir / row["label"]
            if compute_file_sha256(dest_lbl) != label_shas[row["id"]]:
                raise ValueError(f"Val/Test label for {row['id']} was unexpectedly altered")

    # 8. Generate and write output artifacts
    # manifest.json
    atomic_write_json(out_dir / "manifest.json", output_manifest_rows)

    # data.yaml
    atomic_write_text(out_dir / "data.yaml", generate_data_yaml_text(out_dir))

    # statistics.json
    statistics_records = calculate_dataset_statistics(output_manifest_rows)
    atomic_write_json(out_dir / "statistics.json", statistics_records)

    # review-changes.json
    review_changes_payload = {
        "version": 1,
        "sourceManifestSha256": source_manifest_sha,
        "reviewPatchSha256": review_patch_sha,
        "reviewAuthority": review_data["reviewAuthority"],
        "reviewState": review_data["reviewState"],
        "totalChanges": len(review_data["changes"]),
        "changes": review_data["changes"],
    }
    atomic_write_json(out_dir / "review-changes.json", review_changes_payload)

    # revision-summary.json
    train_count = sum(1 for r in output_manifest_rows if r["split"] == "train")
    val_count = sum(1 for r in output_manifest_rows if r["split"] == "val")
    test_count = sum(1 for r in output_manifest_rows if r["split"] == "test")
    total_count = len(output_manifest_rows)

    summary_payload = {
        "candidate": True,
        "review_state": "candidate",
        "review_authority": review_data["reviewAuthority"],
        "audit_disclaimer": "AI coordinator direct visual review; not independent human verification. Val and Test splits remain unreviewed semantically.",
        "source_untouched": True,
        "source_manifest_sha256": source_manifest_sha,
        "review_patch_sha256": review_patch_sha,
        "changed_train_images_count": len(changes_by_image),
        "changed_boxes_count": len(review_data["changes"]),
        "class_transitions": {
            "0_to_1": count_0_to_1,
            "1_to_0": count_1_to_0,
        },
        "image_counts": {
            "train": train_count,
            "val": val_count,
            "test": test_count,
            "total": total_count,
        },
        "split_counts": {
            "train": train_count,
            "val": val_count,
            "test": test_count,
            "total": total_count,
        },
        "untouched_val_test_label_hashes": True,
        "image_materialization": {
            "method": materialization_method,
            "hardlink_count": hardlink_count,
            "copy_count": copy_count,
        },
    }
    atomic_write_json(out_dir / "revision-summary.json", summary_payload)

    return summary_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="datasets/shwd_reviewed_v11",
        help="Path to source dataset directory (default: datasets/shwd_reviewed_v11)",
    )
    parser.add_argument(
        "--review",
        required=True,
        help="Path to review patch JSON file",
    )
    parser.add_argument(
        "--output",
        default="datasets/shwd_reviewed_v12_semantic_candidate",
        help="Output directory under datasets/ (default: datasets/shwd_reviewed_v12_semantic_candidate)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Project root directory (default: current working directory)",
    )

    args = parser.parse_args(argv)

    try:
        summary = prepare_semantic_label_revision(
            dataset=args.dataset,
            review=args.review,
            output=args.output,
            root=args.root,
        )
        print("Dataset revision candidate created successfully:")
        print(f"  Review Authority: {summary['review_authority']}")
        print(f"  Changed train images: {summary['changed_train_images_count']}")
        print(f"  Changed boxes: {summary['changed_boxes_count']} (0->1: {summary['class_transitions']['0_to_1']}, 1->0: {summary['class_transitions']['1_to_0']})")
        print(f"  Split counts: train={summary['split_counts']['train']}, val={summary['split_counts']['val']}, test={summary['split_counts']['test']}")
        print(f"  Image materialization: {summary['image_materialization']['method']} (hardlink={summary['image_materialization']['hardlink_count']}, copy={summary['image_materialization']['copy_count']})")
        print("  Val/Test: Byte-identical, untouched")
        return 0
    except Exception as exc:
        print(f"Error preparing semantic label revision: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
