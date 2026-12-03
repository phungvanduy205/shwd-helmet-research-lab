#!/usr/bin/env python3
"""
Immutable append-only supplement builder for audited YOLO head datasets.

Appends visually reviewed additions to an existing audited base dataset while:
- Retaining exact 70/15/15 train/val/test split ratios (14/3/3 per 20).
- Preserving every original base record, file, label, and split unchanged.
- Validating base and reviewed input hashes, dimensions, YOLO geometry, and reviews.
- Performing exact image SHA and decoded RGB de-duplication.
- Emitting standard dataset artifacts: manifest, summary, audit, statistics,
  metadata, data.yaml, split_manifest.csv, image_inventory.csv, and README.md.
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from PIL import Image


class OutputExistsError(FileExistsError, ValueError):
    """Raised when output path already exists."""
    pass


HEX_64_REGEX = re.compile(r"^[0-9a-fA-F]{64}$")
ID_TOKEN_REGEX = re.compile(r"^[A-Za-z0-9_-]+$")
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES = ("train", "val", "test")
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
DEFAULT_EXCLUSIONS = (
    Path(__file__).resolve().parents[1]
    / "docs/model-quality/development-image-exclusions.json"
)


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
    """
    Ensure path and none of its intermediate ancestors are symlinks or junctions.
    Walks upwards along unresolved ancestors to ensure no escaping links.
    """
    try:
        curr: Optional[Path] = path if path.is_absolute() else path.absolute()
    except Exception:
        curr = path

    visited: Set[Path] = set()
    while curr is not None and curr not in visited:
        visited.add(curr)
        if is_symlink_or_junction(curr):
            raise ValueError(
                f"Symlink or junction disallowed in {context}: '{curr}'"
            )
        parent = curr.parent
        if parent == curr:
            break
        curr = parent


def validate_sha256_hex(val: Any, field_name: str) -> str:
    """Validate that val is a 64-character hexadecimal SHA-256 string."""
    if not isinstance(val, str) or not HEX_64_REGEX.fullmatch(val):
        raise ValueError(f"Invalid 64-character SHA-256 hex string for {field_name}: {val!r}")
    return val.lower()


def validate_id_token(id_val: Any, context: str) -> str:
    """Validate safe filename identifier token using raw token equality without whitespace normalization."""
    if not isinstance(id_val, str) or not id_val:
        raise ValueError(f"Invalid id {id_val!r} in {context}: must be non-empty string")
    if not ID_TOKEN_REGEX.fullmatch(id_val):
        raise ValueError(
            f"Invalid id token {id_val!r} in {context}: must match regex ^[A-Za-z0-9_-]+$"
        )
    return id_val


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file in streaming chunks."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def compute_decoded_rgb_hash(
    image_path: Path, expected_width: int, expected_height: int
) -> Tuple[str, int, int]:
    """
    Open image, verify dimensions, and compute decoded RGB SHA-256:
    sha256(f'{width}x{height}:'.encode('ascii') + RGB_bytes).
    """
    legacy, _, width, height = compute_decoded_rgb_hashes(
        image_path, expected_width, expected_height
    )
    return legacy, width, height


def compute_decoded_rgb_hashes(
    image_path: Path, expected_width: int, expected_height: int
) -> Tuple[str, str, int, int]:
    """Keep legacy manifest identity and source-catalog identity from one decode."""
    with Image.open(image_path) as img:
        actual_width, actual_height = img.size
        if actual_width != expected_width or actual_height != expected_height:
            raise ValueError(
                f"Dimension mismatch for {image_path}: "
                f"expected {expected_width}x{expected_height}, got {actual_width}x{actual_height}"
            )
        rgb_img = img.convert("RGB")
        rgb_bytes = rgb_img.tobytes()
        prefix = f"{actual_width}x{actual_height}:".encode("ascii")
        rgb_hash = hashlib.sha256(prefix + rgb_bytes).hexdigest().lower()
        canonical = hashlib.sha256(
            f"{actual_width}x{actual_height}_RGB:".encode("ascii") + rgb_bytes
        ).hexdigest().lower()
        return rgb_hash, canonical, actual_width, actual_height


def source_filename_group(value: str) -> str:
    """Recognize Roboflow re-encodings without treating arbitrary suffixes as aliases."""
    filename = value.replace("\\", "/").rsplit("/", 1)[-1].strip().casefold()
    return filename.split(".rf.", 1)[0] if ".rf." in filename else Path(filename).stem


def load_development_exclusions(path: Path) -> Tuple[Dict[str, Set[str]], Dict[str, Any]]:
    check_no_symlinks(path, "development exclusions")
    raw = path.read_bytes()
    registry = json.loads(raw.decode("utf-8"))
    if not isinstance(registry, dict) or registry.get("schema_version") != 1:
        raise ValueError("Invalid development-exclusion registry schema")
    records = registry.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Development-exclusion registry must contain records")
    index: Dict[str, Set[str]] = {key: set() for key in ("ids", "groups", "file", "rgb")}
    for row in records:
        if not isinstance(row, dict) or row.get("keep_outside_train_val_test") is not True:
            raise ValueError("Invalid development-exclusion record")
        if not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError("Development-exclusion record needs an id")
        index["ids"].add(row["id"].casefold())
        aliases = row.get("source_aliases", [])
        if not isinstance(aliases, list) or any(not isinstance(x, str) or not x.strip() for x in aliases):
            raise ValueError("Invalid development-exclusion source aliases")
        index["ids"].update(alias.casefold() for alias in aliases)
        for field in ("source_filename", "source_filename_group"):
            if field in row:
                if not isinstance(row[field], str) or not row[field].strip():
                    raise ValueError("Invalid development-exclusion source group")
                index["groups"].add(source_filename_group(row[field]))
        for field, key in (("file_sha256", "file"), ("pixel_sha256", "rgb")):
            if field in row:
                index[key].add(validate_sha256_hex(row[field], field))
    return index, {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "records": len(records),
        "scope": "new additions only; ids, declared source groups, actual bytes and decoded RGB (legacy and source-catalog hash conventions)",
        "sceneIndependenceExhaustive": False,
    }


def reject_development_overlap(
    record: Dict[str, Any], image_sha: str, rgb_sha: str, index: Dict[str, Set[str]],
    *, canonical_pixel_sha: Optional[str] = None,
) -> None:
    identities = {record["id"].casefold()}
    aliases = record.get("source_aliases", [])
    if not isinstance(aliases, list) or any(not isinstance(x, str) for x in aliases):
        raise ValueError("Invalid addition source aliases")
    identities.update(alias.casefold() for alias in aliases)
    provenance = record.get("provenance", {})
    groups = {
        source_filename_group(value) for value in (
            record.get("source_filename"), record.get("source_filename_group"),
            provenance.get("source_id"),
        ) if isinstance(value, str) and value.strip()
    }
    reason = next((name for name, matches in (
        ("id/source alias", identities & index["ids"]),
        ("source filename group", groups & index["groups"]),
        ("image bytes", image_sha.lower() in index["file"]),
        ("decoded RGB pixels", bool({rgb_sha.lower(), (canonical_pixel_sha or "").lower()} & index["rgb"])),
    ) if matches), None)
    if reason:
        raise ValueError(f"Development-only image rejected ({reason}): {record['id']}")


def validate_safe_relative_path(rel_str: Any, base_dir: Path, field_name: str) -> Path:
    """Validate that rel_str is a safe POSIX relative path that resolves inside base_dir."""
    if not isinstance(rel_str, str) or not rel_str:
        raise ValueError(f"Path for {field_name} must be a non-empty string, got {rel_str!r}")
    if "\\" in rel_str:
        raise ValueError(
            f"Path '{rel_str}' for {field_name} contains backslashes, expected relative POSIX path"
        )
    p = Path(rel_str)
    if p.is_absolute():
        raise ValueError(f"Path '{rel_str}' for {field_name} must be relative, not absolute")
    if ".." in p.parts:
        raise ValueError(f"Path '{rel_str}' for {field_name} contains '..' directory traversal")

    target = base_dir / p
    check_no_symlinks(target, field_name)
    resolved_base = base_dir.resolve()
    target_path = target.resolve()
    if resolved_base not in target_path.parents and target_path != resolved_base:
        raise ValueError(
            f"Path '{rel_str}' for {field_name} resolves outside base directory '{base_dir}'"
        )
    return target


def check_path_collision(output_path: Path, other_path: Path, name: str) -> None:
    """Ensure output_path is not equal to, inside, or an ancestor of other_path."""
    try:
        out_res = output_path.resolve()
        other_res = other_path.resolve()
    except Exception as e:
        raise ValueError(f"Could not resolve paths {output_path} or {other_path}: {e}")

    if out_res == other_res:
        raise ValueError(f"Output path '{output_path}' is equal to {name} path '{other_path}'")
    if other_res in out_res.parents:
        raise ValueError(f"Output path '{output_path}' is inside {name} path '{other_path}'")
    if out_res in other_res.parents:
        raise ValueError(f"Output path '{output_path}' is an ancestor of {name} path '{other_path}'")


def validate_yolo_labels(
    label_path: Path, expected_counts: Dict[str, Any], allow_empty: bool = False
) -> Dict[str, int]:
    """
    Validate YOLO label file contents:
    - 5 finite numbers per line: class xc yc w h
    - class must be integer 0 or 1
    - positive dimensions (w > 0, h > 0)
    - coordinates and box edges within [0, 1] with tolerance 1e-6
    - class counts match expected_counts
    - non-empty file unless allow_empty is True
    """
    text = label_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines and not allow_empty:
        raise ValueError(
            f"Label file '{label_path}' is empty, but empty labels are disallowed in this version"
        )

    actual_counts = {"0": 0, "1": 0}
    tol = 1e-6

    for line_idx, line in enumerate(lines, 1):
        tokens = line.split()
        if len(tokens) != 5:
            raise ValueError(
                f"Invalid YOLO label at {label_path}:{line_idx}: expected 5 tokens, got {len(tokens)}: {line!r}"
            )

        parsed_vals: List[float] = []
        for t in tokens:
            try:
                v = float(t)
            except ValueError:
                raise ValueError(
                    f"Non-numeric token '{t}' at {label_path}:{line_idx}"
                )
            if not math.isfinite(v):
                raise ValueError(
                    f"Non-finite numeric value '{t}' at {label_path}:{line_idx}"
                )
            parsed_vals.append(v)

        cls_val, xc, yc, w, h = parsed_vals

        cls_int = int(cls_val)
        if cls_val != cls_int or cls_int not in (0, 1):
            raise ValueError(
                f"Invalid class index {cls_val} at {label_path}:{line_idx} (must be integer 0 or 1)"
            )

        if w <= 0.0 or h <= 0.0:
            raise ValueError(
                f"Non-positive dimensions w={w}, h={h} at {label_path}:{line_idx}"
            )

        if xc < -tol or xc > 1.0 + tol or yc < -tol or yc > 1.0 + tol:
            raise ValueError(
                f"Center coordinates ({xc}, {yc}) out of bounds [0, 1] at {label_path}:{line_idx}"
            )

        x1 = xc - w / 2.0
        y1 = yc - h / 2.0
        x2 = xc + w / 2.0
        y2 = yc + h / 2.0

        if x1 < -tol or y1 < -tol or x2 > 1.0 + tol or y2 > 1.0 + tol:
            raise ValueError(
                f"Bounding box edges [{x1}, {y1}, {x2}, {y2}] exceed [0, 1] at {label_path}:{line_idx}"
            )

        actual_counts[str(cls_int)] += 1

    exp_0 = int(expected_counts.get("0", expected_counts.get(0, 0)))
    exp_1 = int(expected_counts.get("1", expected_counts.get(1, 0)))
    if actual_counts["0"] != exp_0 or actual_counts["1"] != exp_1:
        raise ValueError(
            f"Class count mismatch in {label_path}: expected {{\"0\": {exp_0}, \"1\": {exp_1}}}, "
            f"found {actual_counts}"
        )

    return actual_counts


def validate_base_dataset(
    base_dir: Path, expected_base_sha: str, revision_baseline: Optional[Path] = None
) -> Tuple[List[Dict[str, Any]], Set[str], Set[str], Set[str], Set[str], Set[str], Dict[str, str]]:
    """
    Validate base dataset compliance:
    - manifest bytes match expected_base_sha
    - summary.json has complete=true and matching manifestSha
    - audit.json has state='passed', or explicit train-only revision lineage validates
    - exact 70/15/15 split ratio, count divisible by 20
    - synthetic rows train-only
    - safe relative paths, no symlinks/junctions, unique ids and paths
    - matching file hashes, dimensions, decoded RGB, and YOLO annotations
    - summary counts and totalImages match manifest if declared
    """
    check_no_symlinks(base_dir, "base directory")
    if not base_dir.exists() or not base_dir.is_dir():
        raise ValueError(f"Base path '{base_dir}' does not exist or is not a directory")

    expected_sha = validate_sha256_hex(expected_base_sha, "expected_base_sha")

    manifest_path = base_dir / "manifest.json"
    check_no_symlinks(manifest_path, "base manifest")
    if not manifest_path.exists() or not manifest_path.is_file():
        raise ValueError(f"Base manifest not found at '{manifest_path}'")

    manifest_bytes = manifest_path.read_bytes()
    actual_manifest_sha = hashlib.sha256(manifest_bytes).hexdigest().lower()
    if actual_manifest_sha != expected_sha:
        raise ValueError(
            f"Base manifest SHA mismatch: expected {expected_sha}, got {actual_manifest_sha}"
        )

    try:
        base_manifest = json.loads(manifest_bytes.decode("utf-8"))
    except Exception as e:
        raise ValueError(f"Failed to parse base manifest.json as UTF-8 JSON: {e}")

    if not isinstance(base_manifest, list):
        raise ValueError("Base manifest.json must be a JSON list")
    if len(base_manifest) == 0:
        raise ValueError("Base manifest.json must not be empty")
    if len(base_manifest) % 20 != 0:
        raise ValueError(
            f"Base manifest image count ({len(base_manifest)}) must be divisible by 20"
        )

    # Validate base summary.json
    summary_path = base_dir / "summary.json"
    check_no_symlinks(summary_path, "base summary")
    if not summary_path.exists() or not summary_path.is_file():
        raise ValueError(f"Base summary.json not found at '{summary_path}'")
    try:
        base_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise ValueError(f"Failed to parse base summary.json: {e}")
    if not isinstance(base_summary, dict):
        raise ValueError("Base summary.json must be a JSON object")
    if base_summary.get("complete") is not True:
        raise ValueError("Base summary.json must have complete: true")
    summary_sha = validate_sha256_hex(base_summary.get("manifestSha"), "summary.manifestSha")
    if summary_sha != expected_sha:
        raise ValueError(
            f"Base summary manifestSha mismatch: expected {expected_sha}, got {summary_sha}"
        )

    # Validate base audit.json
    audit_path = base_dir / "audit.json"
    check_no_symlinks(audit_path, "base audit")
    if not audit_path.exists() and revision_baseline is not None:
        validate_revision_lineage(base_dir, expected_sha, revision_baseline)
    elif not audit_path.exists() or not audit_path.is_file():
        raise ValueError(f"Base audit.json not found at '{audit_path}'")
    else:
        try:
            base_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception as e:
            raise ValueError(f"Failed to parse base audit.json: {e}")
        if not isinstance(base_audit, dict):
            raise ValueError("Base audit.json must be a JSON object")
        if base_audit.get("state") != "passed":
            raise ValueError(f"Base audit state must be 'passed', got {base_audit.get('state')!r}")
        audit_sha = validate_sha256_hex(base_audit.get("manifestSha"), "audit.manifestSha")
        if audit_sha != expected_sha:
            raise ValueError(
                f"Base audit manifestSha mismatch: expected {expected_sha}, got {audit_sha}"
            )

    # Check 70/15/15 ratio
    total_base = len(base_manifest)
    train_count = sum(1 for r in base_manifest if r.get("split") == "train")
    val_count = sum(1 for r in base_manifest if r.get("split") == "val")
    test_count = sum(1 for r in base_manifest if r.get("split") == "test")

    # Validate declared base summary totalImages / total_images if supplied
    for total_key in ("totalImages", "total_images"):
        if total_key in base_summary and base_summary[total_key] is not None:
            try:
                decl_total = int(base_summary[total_key])
            except (ValueError, TypeError):
                raise ValueError(
                    f"Base summary {total_key} must be an integer, got {base_summary[total_key]!r}"
                )
            if decl_total != total_base:
                raise ValueError(
                    f"Base summary {total_key} mismatch: declared {decl_total}, actual {total_base}"
                )

    # Validate declared base summary counts if supplied
    if "counts" in base_summary and base_summary["counts"] is not None:
        counts_obj = base_summary["counts"]
        if not isinstance(counts_obj, dict):
            raise ValueError(f"Base summary counts must be a JSON object, got {type(counts_obj).__name__}")
        if "total" in counts_obj and counts_obj["total"] is not None:
            if int(counts_obj["total"]) != total_base:
                raise ValueError(
                    f"Base summary counts.total mismatch: declared {counts_obj['total']}, actual {total_base}"
                )
        if "train" in counts_obj and counts_obj["train"] is not None:
            if int(counts_obj["train"]) != train_count:
                raise ValueError(
                    f"Base summary counts.train mismatch: declared {counts_obj['train']}, actual {train_count}"
                )
        if "val" in counts_obj and counts_obj["val"] is not None:
            if int(counts_obj["val"]) != val_count:
                raise ValueError(
                    f"Base summary counts.val mismatch: declared {counts_obj['val']}, actual {val_count}"
                )
        if "test" in counts_obj and counts_obj["test"] is not None:
            if int(counts_obj["test"]) != test_count:
                raise ValueError(
                    f"Base summary counts.test mismatch: declared {counts_obj['test']}, actual {test_count}"
                )

    exp_train = total_base * 14 // 20
    exp_val = total_base * 3 // 20
    exp_test = total_base * 3 // 20

    if train_count != exp_train or val_count != exp_val or test_count != exp_test:
        raise ValueError(
            f"Base dataset splits must be exact 70/15/15 ({exp_train}/{exp_val}/{exp_test}), "
            f"got {train_count}/{val_count}/{test_count}"
        )

    base_ids: Set[str] = set()
    base_img_rels: Set[str] = set()
    base_lbl_rels: Set[str] = set()
    base_image_shas: Set[str] = set()
    base_rgb_hashes: Set[str] = set()
    base_group_splits: Dict[str, str] = {}

    for idx, rec in enumerate(base_manifest):
        if not isinstance(rec, dict):
            raise ValueError(f"Base manifest row {idx} is not a JSON object")

        rid = validate_id_token(rec.get("id"), f"base record {idx}")
        if rid in base_ids:
            raise ValueError(f"Duplicate id '{rid}' in base manifest")
        base_ids.add(rid)

        split = rec.get("split")
        if split not in SPLIT_NAMES:
            raise ValueError(f"Invalid split {split!r} in base record '{rid}'")

        if rec.get("synthetic") is True and split != "train":
            raise ValueError(
                f"Synthetic row '{rid}' in base dataset has split '{split}', must be 'train'"
            )

        # Track scene groups
        for grp_key in ("group", "source_group"):
            grp_val = rec.get(grp_key)
            if grp_val and isinstance(grp_val, str):
                if grp_val in base_group_splits and base_group_splits[grp_val] != split:
                    raise ValueError(
                        f"Inconsistent split for group '{grp_val}' in base manifest: "
                        f"saw '{base_group_splits[grp_val]}' and '{split}'"
                    )
                base_group_splits[grp_val] = split

        rel_img = rec.get("image")
        rel_lbl = rec.get("label")
        if not rel_img or not rel_lbl:
            raise ValueError(f"Missing image or label relative path in base record '{rid}'")

        if rel_img in base_img_rels:
            raise ValueError(f"Duplicate destination image path '{rel_img}' in base manifest")
        base_img_rels.add(rel_img)

        if rel_lbl in base_lbl_rels:
            raise ValueError(f"Duplicate destination label path '{rel_lbl}' in base manifest")
        base_lbl_rels.add(rel_lbl)

        full_img = validate_safe_relative_path(rel_img, base_dir, f"base '{rid}' image")
        full_lbl = validate_safe_relative_path(rel_lbl, base_dir, f"base '{rid}' label")

        check_no_symlinks(full_img, f"base '{rid}' image")
        check_no_symlinks(full_lbl, f"base '{rid}' label")

        if not full_img.exists() or not full_img.is_file():
            raise ValueError(f"Base image file missing: '{full_img}'")

        if not full_lbl.exists() or not full_lbl.is_file():
            raise ValueError(f"Base label file missing: '{full_lbl}'")

        img_sha = validate_sha256_hex(rec.get("sha256"), f"base '{rid}' sha256")
        lbl_sha = validate_sha256_hex(rec.get("label_sha256"), f"base '{rid}' label_sha256")

        actual_img_sha = compute_file_sha256(full_img)
        if actual_img_sha != img_sha:
            raise ValueError(
                f"Image file SHA-256 mismatch for base record '{rid}': "
                f"manifest {img_sha}, actual {actual_img_sha}"
            )
        base_image_shas.add(actual_img_sha)

        actual_lbl_sha = compute_file_sha256(full_lbl)
        if actual_lbl_sha != lbl_sha:
            raise ValueError(
                f"Label file SHA-256 mismatch for base record '{rid}': "
                f"manifest {lbl_sha}, actual {actual_lbl_sha}"
            )

        w = rec.get("width")
        h = rec.get("height")
        if not isinstance(w, int) or not isinstance(h, int) or w <= 0 or h <= 0:
            raise ValueError(f"Invalid dimensions for base record '{rid}': {w}x{h}")

        rgb_hash, _, _ = compute_decoded_rgb_hash(full_img, w, h)
        base_rgb_hashes.add(rgb_hash)

        counts = rec.get("class_counts")
        if not isinstance(counts, dict):
            raise ValueError(f"Invalid class_counts in base record '{rid}'")

        # Allow empty labels in base if base record specified counts of 0
        exp_0 = int(counts.get("0", counts.get(0, 0)))
        exp_1 = int(counts.get("1", counts.get(1, 0)))
        validate_yolo_labels(full_lbl, counts, allow_empty=(exp_0 == 0 and exp_1 == 0))
        if (idx + 1) % 1000 == 0:
            print(json.dumps({"validation": base_dir.name, "images": idx + 1,
                              "total": len(base_manifest)}), file=sys.stderr, flush=True)

    return (
        base_manifest,
        base_ids,
        base_img_rels,
        base_lbl_rels,
        base_image_shas,
        base_rgb_hashes,
        base_group_splits,
    )


def validate_revision_lineage(
    base_dir: Path, expected_sha: str, revision_baseline: Path
) -> Dict[str, Any]:
    """Verify an existing train-only revision without manufacturing a passed audit."""
    if __package__:
        from .training_dataset_revision import validate_training_dataset
    else:
        from training_dataset_revision import validate_training_dataset

    baseline = Path(revision_baseline)
    check_no_symlinks(baseline, "revision baseline")
    if baseline.resolve() == base_dir.resolve():
        raise ValueError("Revision baseline must be separate from the revised base")
    # Reuse the complete audited-base integrity checks on the original baseline.
    baseline_manifest = baseline / "manifest.json"
    check_no_symlinks(baseline_manifest, "revision baseline manifest")
    baseline_sha = compute_file_sha256(baseline_manifest)
    validate_base_dataset(baseline, baseline_sha)
    lineage = validate_training_dataset(base_dir, baseline)
    if lineage.get("isBaseline") is not False:
        raise ValueError("Expected a verified train-only dataset revision")
    if lineage.get("candidateManifestSha256") != expected_sha:
        raise ValueError("Verified revision manifest does not match expected base SHA")
    return lineage


def validate_reviewed_dataset(
    reviewed_path: Path,
    base_ids: Set[str],
    base_image_shas: Set[str],
    base_rgb_hashes: Set[str],
    base_group_splits: Dict[str, str],
    output_path: Path,
    exclusions: Optional[Dict[str, Set[str]]] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Validate reviewed input file and records:
    - schema_version == 1, review_method == 'local_visual_review', human_reviewed is False
    - non-empty, divisible by 20, exact 70/15/15
    - review booleans strictly True
    - provenance complete with license, source_url, valid archive hashes
    - source images/labels exist, absolute, no symlinks/junctions, correct hashes/dimensions/YOLO
    - no duplicate IDs, no duplicate image SHA, no duplicate decoded RGB
    - scene_group split consistency and no leakage to base splits
    - preserves optional evidence fields if present
    """
    check_no_symlinks(reviewed_path, "reviewed file")
    if not reviewed_path.exists() or not reviewed_path.is_file():
        raise ValueError(f"Reviewed file not found at '{reviewed_path}'")

    reviewed_bytes = reviewed_path.read_bytes()
    reviewed_sha = hashlib.sha256(reviewed_bytes).hexdigest().lower()

    try:
        reviewed_obj = json.loads(reviewed_bytes.decode("utf-8"))
    except Exception as e:
        raise ValueError(f"Failed to parse reviewed JSON file as UTF-8 JSON: {e}")

    if not isinstance(reviewed_obj, dict):
        raise ValueError("Reviewed file root must be a JSON object")

    if reviewed_obj.get("schema_version") != 1:
        raise ValueError(
            f"Reviewed schema_version must be 1, got {reviewed_obj.get('schema_version')!r}"
        )
    if reviewed_obj.get("review_method") != "local_visual_review":
        raise ValueError(
            f"Reviewed review_method must be 'local_visual_review', "
            f"got {reviewed_obj.get('review_method')!r}"
        )
    if reviewed_obj.get("human_reviewed") is not False:
        raise ValueError(
            "Reject false human_reviewed claims: root human_reviewed must be explicitly false"
        )

    records = reviewed_obj.get("records")
    if not isinstance(records, list):
        raise ValueError("Reviewed file 'records' must be a JSON list")
    if len(records) == 0:
        raise ValueError("New additions must be non-empty")
    if len(records) % 20 != 0:
        raise ValueError(f"Additions count ({len(records)}) must be divisible by 20")

    total_additions = len(records)
    n_train = sum(1 for r in records if r.get("split") == "train")
    n_val = sum(1 for r in records if r.get("split") == "val")
    n_test = sum(1 for r in records if r.get("split") == "test")

    exp_train = total_additions * 14 // 20
    exp_val = total_additions * 3 // 20
    exp_test = total_additions * 3 // 20

    if n_train != exp_train or n_val != exp_val or n_test != exp_test:
        raise ValueError(
            f"Additions must have exact 70/15/15 ratio ({exp_train}/{exp_val}/{exp_test}), "
            f"got {n_train}/{n_val}/{n_test}"
        )

    added_ids: Set[str] = set()
    added_image_shas: Set[str] = set()
    added_rgb_hashes: Set[str] = set()
    addition_group_splits: Dict[str, str] = {}
    validated_new_rows: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Reviewed record {idx} is not a JSON object")

        rid = validate_id_token(rec.get("id"), f"reviewed record {idx}")
        if rid in base_ids:
            raise ValueError(f"Duplicate id '{rid}' between reviewed addition and base dataset")
        if rid in added_ids:
            raise ValueError(f"Duplicate id '{rid}' within reviewed additions")
        added_ids.add(rid)

        split = rec.get("split")
        if split not in SPLIT_NAMES:
            raise ValueError(f"Invalid split {split!r} in reviewed record '{rid}'")

        # Review booleans
        for bool_field in (
            "accepted",
            "visual_review_passed",
            "annotation_review_passed",
            "duplicate_review_passed",
            "construction_scene",
        ):
            val = rec.get(bool_field)
            if type(val) is not bool or val is not True:
                raise ValueError(
                    f"Reviewed record '{rid}' field '{bool_field}' must be exact True boolean, got {val!r}"
                )

        if rec.get("reviewer") != "coordinator_visual_review":
            raise ValueError(
                f"Reviewed record '{rid}' reviewer must be 'coordinator_visual_review', "
                f"got {rec.get('reviewer')!r}"
            )

        notes = rec.get("review_notes")
        if not isinstance(notes, str) or not notes.strip():
            raise ValueError(f"Reviewed record '{rid}' must have non-empty review_notes")

        # Scene group validation
        scene_grp = rec.get("scene_group") or rec.get("group")
        if not isinstance(scene_grp, str) or not scene_grp.strip():
            raise ValueError(f"Reviewed record '{rid}' must have non-empty scene_group")

        groups_to_check: Set[str] = set()
        for gk in ("scene_group", "group", "source_group"):
            gv = rec.get(gk)
            if isinstance(gv, str) and gv.strip():
                groups_to_check.add(gv.strip())
        if not groups_to_check:
            groups_to_check.add(scene_grp)

        for grp in groups_to_check:
            if grp in addition_group_splits and addition_group_splits[grp] != split:
                raise ValueError(
                    f"Scene group leakage in additions: scene_group '{grp}' has conflicting splits "
                    f"'{addition_group_splits[grp]}' and '{split}'"
                )
            addition_group_splits[grp] = split

            if grp in base_group_splits and base_group_splits[grp] != split:
                raise ValueError(
                    f"Scene group leakage between additions and base: scene_group '{grp}' has split "
                    f"'{split}' in additions, but base group has split '{base_group_splits[grp]}'"
                )

        # Provenance validation
        prov = rec.get("provenance")
        if not isinstance(prov, dict):
            raise ValueError(f"Reviewed record '{rid}' must contain provenance dictionary")

        lic = prov.get("license")
        if not isinstance(lic, str) or not lic.strip():
            raise ValueError(f"Reviewed record '{rid}' provenance must have non-empty license")

        src_url = prov.get("source_url")
        if not isinstance(src_url, str) or not src_url.strip():
            raise ValueError(f"Reviewed record '{rid}' provenance must have non-empty source_url")

        src_id = prov.get("source_id")
        if not isinstance(src_id, str) or not src_id.strip():
            raise ValueError(f"Reviewed record '{rid}' provenance must have non-empty source_id")

        validate_sha256_hex(prov.get("archive_sha256"), f"record '{rid}' archive_sha256")
        validate_sha256_hex(
            prov.get("source_annotation_sha256"), f"record '{rid}' source_annotation_sha256"
        )
        if "modifications" not in prov:
            raise ValueError(
                f"Reviewed record '{rid}' provenance must declare modifications field"
            )

        # Source image check
        src_img_str = rec.get("source_image")
        if not isinstance(src_img_str, str) or not src_img_str:
            raise ValueError(f"Missing source_image for record '{rid}'")
        src_img_path = Path(src_img_str)
        if not src_img_path.is_absolute():
            raise ValueError(f"source_image for '{rid}' must be an absolute path: {src_img_str}")
        check_no_symlinks(src_img_path, f"record '{rid}' source_image")
        if not src_img_path.exists() or not src_img_path.is_file():
            raise ValueError(f"source_image for '{rid}' not found: {src_img_path}")

        check_path_collision(output_path, src_img_path, f"record '{rid}' source_image")
        check_path_collision(output_path, src_img_path.parent, f"record '{rid}' source_image parent")

        ext = src_img_path.suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTS:
            raise ValueError(
                f"source_image extension '{ext}' for '{rid}' not allowed (must be jpg, jpeg, png)"
            )

        # Source label check
        src_lbl_str = rec.get("source_label")
        if not isinstance(src_lbl_str, str) or not src_lbl_str:
            raise ValueError(f"Missing source_label for record '{rid}'")
        src_lbl_path = Path(src_lbl_str)
        if not src_lbl_path.is_absolute():
            raise ValueError(f"source_label for '{rid}' must be an absolute path: {src_lbl_str}")
        check_no_symlinks(src_lbl_path, f"record '{rid}' source_label")
        if not src_lbl_path.exists() or not src_lbl_path.is_file():
            raise ValueError(f"source_label for '{rid}' not found: {src_lbl_path}")

        check_path_collision(output_path, src_lbl_path, f"record '{rid}' source_label")
        check_path_collision(output_path, src_lbl_path.parent, f"record '{rid}' source_label parent")

        if src_lbl_path.suffix.lower() != ".txt":
            raise ValueError(f"source_label for '{rid}' must have .txt extension")

        # Verify image hashes
        img_sha = validate_sha256_hex(rec.get("sha256"), f"reviewed '{rid}' sha256")
        actual_img_sha = compute_file_sha256(src_img_path)
        if actual_img_sha != img_sha:
            raise ValueError(
                f"Source image SHA-256 mismatch for record '{rid}': expected {img_sha}, got {actual_img_sha}"
            )

        if actual_img_sha in base_image_shas:
            raise ValueError(
                f"Duplicate image SHA-256 between addition '{rid}' and base dataset: {actual_img_sha}"
            )
        if actual_img_sha in added_image_shas:
            raise ValueError(
                f"Duplicate image SHA-256 within additions for record '{rid}': {actual_img_sha}"
            )
        added_image_shas.add(actual_img_sha)

        # Verify label hashes
        lbl_sha = validate_sha256_hex(rec.get("label_sha256"), f"reviewed '{rid}' label_sha256")
        actual_lbl_sha = compute_file_sha256(src_lbl_path)
        if actual_lbl_sha != lbl_sha:
            raise ValueError(
                f"Source label SHA-256 mismatch for record '{rid}': expected {lbl_sha}, got {actual_lbl_sha}"
            )

        # Verify dimensions and decoded RGB hash
        w = rec.get("width")
        h = rec.get("height")
        if not isinstance(w, int) or not isinstance(h, int) or w <= 0 or h <= 0:
            raise ValueError(f"Invalid dimensions for reviewed record '{rid}': {w}x{h}")

        rgb_hash, canonical_pixel_sha, _, _ = compute_decoded_rgb_hashes(src_img_path, w, h)
        if exclusions is not None:
            reject_development_overlap(
                rec, actual_img_sha, rgb_hash, exclusions,
                canonical_pixel_sha=canonical_pixel_sha,
            )
        if rgb_hash in base_rgb_hashes:
            raise ValueError(
                f"Duplicate decoded RGB hash between addition '{rid}' and base dataset: {rgb_hash}"
            )
        if rgb_hash in added_rgb_hashes:
            raise ValueError(
                f"Duplicate decoded RGB hash within additions for record '{rid}': {rgb_hash}"
            )
        added_rgb_hashes.add(rgb_hash)

        # Validate YOLO labels (no empty labels allowed in additions)
        counts = rec.get("class_counts")
        if not isinstance(counts, dict):
            raise ValueError(f"Invalid class_counts in reviewed record '{rid}'")
        actual_counts = validate_yolo_labels(src_lbl_path, counts, allow_empty=False)

        validated_row = {
            "id": rid,
            "split": split,
            "image": f"images/{split}/{rid}{ext}",
            "label": f"labels/{split}/{rid}.txt",
            "sha256": actual_img_sha,
            "label_sha256": actual_lbl_sha,
            "width": w,
            "height": h,
            "class_counts": actual_counts,
            "synthetic": False,
            "group": rec.get("group", scene_grp),
            "source_group": rec.get("source_group", scene_grp),
            "is_new": True,
            "rgb_sha256": rgb_hash,
            "rgb_hash": rgb_hash,
            "scene_group": scene_grp,
            "accepted": True,
            "visual_review_passed": True,
            "annotation_review_passed": True,
            "duplicate_review_passed": True,
            "construction_scene": True,
            "reviewer": rec["reviewer"],
            "review_notes": rec["review_notes"],
            "provenance": copy.deepcopy(prov),
            "_source_image": src_img_path,
            "_source_label": src_lbl_path,
        }

        # Preserve evidence fields when supplied without fabricating missing ones
        for ev_key in (
            "phash",
            "phash_mirror",
            "review_index",
            "nearest_frozen_phash",
            "duplicate_evidence",
            "duplicate_of",
            "duplicate_score",
            "scene_evidence",
            "human_reviewed",
            "scene_independence_exhaustive",
            "duplicate_review_scope",
            "edits",
            "source_label_path",
            "source_label_sha256",
        ):
            if ev_key in rec and rec[ev_key] is not None:
                validated_row[ev_key] = rec[ev_key]

        validated_new_rows.append(validated_row)

    return validated_new_rows, reviewed_sha


def calculate_split_statistics(manifest_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Generate statistics records for train, val, test, and combined splits."""
    stats_list: List[Dict[str, Any]] = []
    for split_name in ("train", "val", "test", "combined"):
        if split_name == "combined":
            recs = manifest_records
        else:
            recs = [r for r in manifest_records if r["split"] == split_name]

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

        stats_list.append(
            {
                "split": split_name,
                "images": len(recs),
                "hat_objects": hat_objs,
                "person_objects": person_objs,
                "total_objects": total_objs,
                "images_with_hat": with_hat,
                "images_with_person": with_person,
                "empty_images": empty_imgs,
            }
        )
    return stats_list


def build(
    base: Union[str, Path],
    reviewed: Union[str, Path],
    output: Union[str, Path],
    expected_base_sha: str,
    revision_baseline: Optional[Union[str, Path]] = None,
    exclusions: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Build immutable append-only YOLO dataset.

    Validates all inputs, copies files using physical copy2, generates deterministic
    manifest and reporting catalogs, and sets audit state to pending_independent_audit.
    """
    base_path = Path(base)
    reviewed_path = Path(reviewed)
    output_path = Path(output)

    # Reject intermediate symlinks/junctions for base/source paths and output
    check_no_symlinks(base_path, "base path")
    check_no_symlinks(reviewed_path, "reviewed path")
    check_no_symlinks(output_path, "output path")

    # Output directory must not already exist
    if output_path.exists():
        raise OutputExistsError(
            f"Output path '{output_path}' already exists; will not overwrite or modify"
        )

    # Reject output equal to, inside, or ancestor of base or reviewed path
    check_path_collision(output_path, base_path, "base")
    check_path_collision(output_path, reviewed_path, "reviewed")
    exclusion_path = Path(exclusions) if exclusions is not None else DEFAULT_EXCLUSIONS
    check_path_collision(output_path, exclusion_path, "development exclusions")
    exclusion_index, exclusion_receipt = load_development_exclusions(exclusion_path)
    revision_path = Path(revision_baseline) if revision_baseline is not None else None
    if revision_path is not None:
        check_path_collision(output_path, revision_path, "revision baseline")
        if (base_path / "audit.json").exists():
            raise ValueError("--revision-baseline is only for a train-only revision without audit.json")

    # Step 1: Complete pre-validation of base dataset
    (
        base_manifest,
        base_ids,
        base_img_rels,
        base_lbl_rels,
        base_image_shas,
        base_rgb_hashes,
        base_group_splits,
    ) = validate_base_dataset(base_path, expected_base_sha, revision_path)
    revision_context = None
    if revision_path is not None:
        revision_context = {
            "baseline": str(revision_path.resolve()),
            "baselineManifestSha": compute_file_sha256(revision_path / "manifest.json"),
            "revisionSummarySha": compute_file_sha256(base_path / "revision-summary.json"),
            "validation": "audited_baseline_integrity_and_train_only_revision_lineage",
            "semanticAnnotationCertification": False,
        }

    # Step 2: Complete pre-validation of reviewed dataset
    validated_new_rows, reviewed_sha = validate_reviewed_dataset(
        reviewed_path,
        base_ids,
        base_image_shas,
        base_rgb_hashes,
        base_group_splits,
        output_path,
        exclusion_index,
    )
    if compute_file_sha256(exclusion_path) != exclusion_receipt["sha256"]:
        raise ValueError("Development-exclusion registry changed during validation")

    # Check for destination collision between base relative paths and added paths
    for row in validated_new_rows:
        if row["image"] in base_img_rels:
            raise ValueError(
                f"Addition destination image path '{row['image']}' collides with base dataset"
            )
        if row["label"] in base_lbl_rels:
            raise ValueError(
                f"Addition destination label path '{row['label']}' collides with base dataset"
            )

    # Sort added rows deterministically by (split_order, id)
    validated_new_rows.sort(key=lambda r: (SPLIT_ORDER[r["split"]], r["id"]))

    # Step 3: Materialize output directory and copy files
    created_output = False
    try:
        try:
            output_path.mkdir(parents=True, exist_ok=False)
            created_output = True
        except FileExistsError as e:
            raise OutputExistsError(
                f"Output path '{output_path}' already exists; will not overwrite or modify"
            ) from e

        for split_dir in ("train", "val", "test"):
            (output_path / "images" / split_dir).mkdir(parents=True, exist_ok=True)
            (output_path / "labels" / split_dir).mkdir(parents=True, exist_ok=True)
        (output_path / "reports").mkdir(parents=True, exist_ok=True)

        # Copy base files unchanged preserving exact relative paths
        for base_rec in base_manifest:
            src_img = base_path / base_rec["image"]
            dst_img = output_path / base_rec["image"]
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst_img)

            src_lbl = base_path / base_rec["label"]
            dst_lbl = output_path / base_rec["label"]
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_lbl, dst_lbl)

        # Copy reviewed source additions
        cleaned_added_manifest_rows: List[Dict[str, Any]] = []
        for new_rec in validated_new_rows:
            src_img = new_rec.pop("_source_image")
            src_lbl = new_rec.pop("_source_label")

            dst_img = output_path / new_rec["image"]
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst_img)

            dst_lbl = output_path / new_rec["label"]
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_lbl, dst_lbl)

            cleaned_added_manifest_rows.append(new_rec)

        # Construct combined manifest preserving all original base records exactly
        combined_manifest = (
            [copy.deepcopy(r) for r in base_manifest] + cleaned_added_manifest_rows
        )
        manifest_bytes = (
            json.dumps(combined_manifest, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
        )
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest().lower()
        (output_path / "manifest.json").write_bytes(manifest_bytes)

        # Statistics
        statistics_list = calculate_split_statistics(combined_manifest)
        stats_bytes = (
            json.dumps(statistics_list, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
        )
        (output_path / "statistics.json").write_bytes(stats_bytes)

        # Counts
        total_images = len(combined_manifest)
        c_train = sum(1 for r in combined_manifest if r["split"] == "train")
        c_val = sum(1 for r in combined_manifest if r["split"] == "val")
        c_test = sum(1 for r in combined_manifest if r["split"] == "test")
        synthetic_count = sum(1 for r in combined_manifest if r.get("synthetic") is True)
        reviewed_images_count = sum(
            1 for r in combined_manifest if r.get("visual_review_passed") is True
        )

        # Candidate suffixes retain their explicit dataset version.
        version_match = re.search(r"(?:^|_)v(\d+)(?:_|$)", output_path.name)
        version_tag = f"v{version_match.group(1)}" if version_match else "v7"

        # Audit: must state pending_independent_audit
        audit_data = {
            "state": "pending_independent_audit",
            "manifestSha": manifest_sha,
            "baseManifestSha": expected_base_sha.lower(),
            "reviewedSha": reviewed_sha,
            "reviewedImages": reviewed_images_count,
            "notes": (
                "Dataset expansion completed; state is pending independent external audit. "
                "Never self-certify passed."
            ),
        }
        if revision_context is not None:
            audit_data["baseRevisionLineage"] = revision_context
        audit_data["developmentExclusions"] = exclusion_receipt
        audit_bytes = (
            json.dumps(audit_data, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
        )
        (output_path / "audit.json").write_bytes(audit_bytes)

        # Metadata
        metadata_data = {
            "source": output_path.name,
            "version": version_tag,
            "seed": 42,
            "seed42": 42,
            "splitMode": "append_preserve_base_70_15_15",
            "mapping": {"0": "hat", "1": "person"},
            "manifestSha": manifest_sha,
            "counts": {
                "combined": {
                    "train": c_train,
                    "val": c_val,
                    "test": c_test,
                    "total": total_images,
                }
            },
            "statistics": statistics_list,
            "notes": [
                f"Dataset expanded from {len(base_manifest)} to {total_images} total images.",
                "Exact 70/15/15 train/val/test splits preserved across base and additions.",
                "Class 0 represents construction hardhat worn on head.",
                "Class 1 represents head without construction hardhat (never full-body person).",
                "Visual review performed by coordinator visual review tooling; human_reviewed is false.",
                "Audit state is pending_independent_audit.",
            ],
        }
        meta_bytes = (
            json.dumps(metadata_data, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
        )
        (output_path / "metadata.json").write_bytes(meta_bytes)

        # data.yaml
        resolved_posix_output = output_path.resolve().as_posix()
        data_yaml_text = (
            f"path: {resolved_posix_output}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"test: images/test\n"
            f"nc: 2\n"
            f"names:\n"
            f"  0: hat\n"
            f"  1: person\n"
        )
        (output_path / "data.yaml").write_text(data_yaml_text, encoding="utf-8")

        # split_manifest.csv
        split_csv_path = output_path / "reports" / "split_manifest.csv"
        with open(split_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "split", "output_image", "output_label"])
            for r in combined_manifest:
                writer.writerow([r["id"], r["split"], r["image"], r["label"]])

        # image_inventory.csv
        inventory_csv_path = output_path / "reports" / "image_inventory.csv"
        with open(inventory_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "width", "height", "hat_objects", "person_objects"])
            for r in combined_manifest:
                writer.writerow(
                    [
                        r["id"],
                        r["width"],
                        r["height"],
                        int(r["class_counts"].get("0", 0)),
                        int(r["class_counts"].get("1", 0)),
                    ]
                )

        # README.md
        readme_text = (
            f"# Audited YOLO Head Dataset ({version_tag} Expansion)\n\n"
            "## Overview\n"
            "This dataset is an immutable, append-only expansion of an audited YOLO head dataset.\n"
            "All base records, images, labels, and splits are preserved verbatim.\n\n"
            "## Split Balance\n"
            "- Train: 70%\n"
            "- Validation: 15%\n"
            "- Test: 15%\n\n"
            "## Class Mapping\n"
            "- `0`: Hardhat worn on head (`hat`)\n"
            "- `1`: Head without hardhat (`person` head, never full body)\n\n"
            "## Provenance and Review Status\n"
            "- Visual review method: `coordinator_visual_review`\n"
            "- Human reviewed: `false` (tool-assisted visual verification, not external human certification)\n"
            "- Audit state: `pending_independent_audit`\n"
            "- Retraining claims: None. No new accuracy assertions are claimed by this builder.\n"
        )
        (output_path / "README.md").write_text(readme_text, encoding="utf-8")

        # Summary data: written ONLY after all catalogs and files succeed
        summary_data = {
            "complete": True,
            "totalImages": total_images,
            "baseImages": len(base_manifest),
            "addedImages": len(cleaned_added_manifest_rows),
            "reviewedImages": reviewed_images_count,
            "counts": {
                "train": c_train,
                "val": c_val,
                "test": c_test,
            },
            "ratios": {
                "train": c_train / total_images,
                "val": c_val / total_images,
                "test": c_test / total_images,
            },
            "syntheticImages": synthetic_count,
            "manifestSha": manifest_sha,
            "baseManifestSha": expected_base_sha.lower(),
            "reviewedSha": reviewed_sha,
            "limitations": [
                "No retraining or new accuracy claims are asserted by this append expansion.",
                "Old split exposure is retained from the audited base dataset.",
                "Visual review was conducted by coordinator visual review tooling, not human certification.",
            ],
        }
        if revision_context is not None:
            summary_data["baseRevisionLineage"] = revision_context
            summary_data["limitations"].append(
                "Base integrity and train-only lineage are verified; semantic correctness of all base labels is not certified."
            )
        if compute_file_sha256(exclusion_path) != exclusion_receipt["sha256"]:
            raise ValueError("Development-exclusion registry changed while copying")
        summary_data["developmentExclusions"] = exclusion_receipt
        summary_bytes = (
            json.dumps(summary_data, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
        )
        (output_path / "summary.json").write_bytes(summary_bytes)

        return summary_data

    except Exception:
        # On failure leave incomplete output for inspection with no complete summary/audit passed.
        # No recursive deletion. Never remove an input, preexisting output, or concurrent output.
        if created_output:
            try:
                summary_file = output_path / "summary.json"
                if summary_file.exists():
                    try:
                        sum_data = json.loads(summary_file.read_text(encoding="utf-8"))
                        sum_data["complete"] = False
                        summary_file.write_text(
                            json.dumps(sum_data, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                    except Exception:
                        summary_file.unlink(missing_ok=True)
                audit_file = output_path / "audit.json"
                if audit_file.exists():
                    try:
                        aud_data = json.loads(audit_file.read_text(encoding="utf-8"))
                        if aud_data.get("state") == "passed":
                            aud_data["state"] = "failed"
                            audit_file.write_text(
                                json.dumps(aud_data, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8",
                            )
                    except Exception:
                        pass
            except Exception:
                pass
        raise


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Append reviewed supplement to audited YOLO head dataset."
    )
    parser.add_argument("--base", required=True, help="Path to base dataset directory.")
    parser.add_argument(
        "--reviewed", required=True, help="Path to reviewed supplement JSON file."
    )
    parser.add_argument(
        "--output", required=True, help="Path to new output dataset directory."
    )
    parser.add_argument(
        "--expected-base-sha",
        required=True,
        help="Expected SHA256 hex of base manifest.json.",
    )
    parser.add_argument(
        "--revision-baseline",
        help="Original audited dataset for validating a train-only revised base without audit.json.",
    )
    parser.add_argument(
        "--exclusions", default=str(DEFAULT_EXCLUSIONS),
        help="Required development-image registry, checked before additions are copied.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    try:
        summary = build(
            base=args.base,
            reviewed=args.reviewed,
            output=args.output,
            expected_base_sha=args.expected_base_sha,
            revision_baseline=args.revision_baseline,
            exclusions=args.exclusions,
        )
        print(
            f"Successfully built supplement: {summary['totalImages']} total images "
            f"({summary['baseImages']} base + {summary['addedImages']} added, "
            f"{summary['reviewedImages']} reviewed)"
        )
    except Exception as e:
        print(f"Error building supplement: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
