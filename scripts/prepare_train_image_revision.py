#!/usr/bin/env python3
"""Prepare candidate training image geometry revisions with audited single-crop pixel replacements.

Explicit review patch schema (version 1):
{
    "version": 1,
    "source_manifest_sha256": "<64-hex parent manifest sha256>",
    "review_state": "candidate",
    "records": [
        {
            "image_id": "<manifest id in train split>",
            "old_image_sha256": "<64-hex sha256 of parent train image>",
            "replacement_image": "<absolute local path to corrected single-crop image>",
            "replacement_sha256": "<64-hex sha256 of replacement image file>",
            "label_sha256": "<64-hex sha256 of unchanged label file>",
            "original_image": "<absolute local path to uncropped source image>",
            "original_image_sha256": "<64-hex sha256 of uncropped source image file>",
            "crop_xyxy": [x1, y1, x2, y2],  # strict ints inside original dimensions
            "decision": "approved_geometry_correction",
            "reason": "<non-empty reason>"
        }
    ]
}
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image
import yaml

try:
    from scripts.training_dataset_revision import sha256_file, validate_training_dataset
except ModuleNotFoundError as err:
    if err.name in ("scripts", "scripts.training_dataset_revision"):
        _root = Path(__file__).resolve().parent.parent
        if str(_root) not in sys.path:
            sys.path.insert(0, str(_root))
        from scripts.training_dataset_revision import sha256_file, validate_training_dataset
    else:
        raise

HEX64_PATTERN = re.compile(r"^[0-9a-f]{64}$")
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def _validate_hex64(val: Any, field: str) -> str:
    if not isinstance(val, str) or not HEX64_PATTERN.match(val.lower()):
        raise ValueError(f"{field} must be a 64-character lowercase hex string: {val!r}")
    return val.lower()


def _is_symlink_or_junction(p: Path) -> bool:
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


def _check_no_symlinks(path: Path, context: str) -> None:
    # Check lexical absolute path ancestors first WITHOUT resolve() to avoid erasing symlink evidence
    curr = path if path.is_absolute() else path.absolute()
    visited: set[Path] = set()
    while curr is not None and curr not in visited:
        visited.add(curr)
        if _is_symlink_or_junction(curr):
            raise ValueError(f"Symlink or junction disallowed in {context}: {curr}")
        parent = curr.parent
        if parent == curr:
            break
        curr = parent


def resolve_bounded_relative_path(base_dir: Path, rel_str: Any, expected_prefix: str, context: str) -> Path:
    if not isinstance(rel_str, str) or not rel_str.strip():
        raise ValueError(f"Path for {context} must be a non-empty string, got {rel_str!r}")
    if "\\" in rel_str:
        raise ValueError(f"Backslash disallowed in relative path for {context}: {rel_str!r}")
    if rel_str.startswith("/"):
        raise ValueError(f"Absolute path disallowed for {context}: {rel_str!r}")
    p = Path(rel_str)
    if p.is_absolute() or bool(p.drive) or bool(p.root):
        raise ValueError(f"Absolute path disallowed for {context}: {rel_str!r}")
    if any(part == ".." for part in p.parts):
        raise ValueError(f"Path traversal ('..') disallowed for {context}: {rel_str!r}")

    norm_prefix = expected_prefix.rstrip("/") + "/"
    if not rel_str.startswith(norm_prefix):
        raise ValueError(f"Path for {context} must start with {norm_prefix!r}, got {rel_str!r}")

    target = base_dir / p
    _check_no_symlinks(target, context)
    return target


def _compute_decoded_rgb_hash(img_rgb: Image.Image, width: int, height: int) -> str:
    prefix = f"{width}x{height}:".encode("ascii")
    return hashlib.sha256(prefix + img_rgb.tobytes()).hexdigest().lower()


def _validate_crop_strict(
    orig_path: Path,
    rep_path: Path,
    crop_xyxy: Any,
    expected_width: int,
    expected_height: int,
) -> tuple[str, int, int]:
    if not isinstance(crop_xyxy, (list, tuple)) or len(crop_xyxy) != 4:
        raise ValueError(f"crop_xyxy must be 4 strict ints, got {crop_xyxy!r}")
    for idx, v in enumerate(crop_xyxy):
        if type(v) is not int:
            raise TypeError(f"crop_xyxy[{idx}] must be strict int, got {type(v).__name__}")

    x1, y1, x2, y2 = crop_xyxy
    if x1 < 0 or y1 < 0:
        raise ValueError(f"Negative crop bounds disallowed: {crop_xyxy}")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Inverted or zero-area crop bounds: {crop_xyxy}")

    crop_w = x2 - x1
    crop_h = y2 - y1
    if crop_w != expected_width or crop_h != expected_height:
        raise ValueError(
            f"Crop dimensions {crop_w}x{crop_h} do not match parent image dimensions {expected_width}x{expected_height}"
        )

    with Image.open(orig_path) as orig_pil, Image.open(rep_path) as rep_pil:
        orig_w, orig_h = orig_pil.size
        if x2 > orig_w or y2 > orig_h:
            raise ValueError(
                f"Crop [{x1}, {y1}, {x2}, {y2}] extends outside original bounds ({orig_w}x{orig_h})"
            )
        if rep_pil.size != (expected_width, expected_height):
            raise ValueError(
                f"Replacement dimensions {rep_pil.size} do not match expected ({expected_width}x{expected_height})"
            )

        orig_crop_rgb = orig_pil.convert("RGB").crop((x1, y1, x2, y2))
        rep_rgb = rep_pil.convert("RGB")

        if orig_crop_rgb.tobytes() != rep_rgb.tobytes():
            raise ValueError(
                f"Replacement image decoded RGB does not match crop of original image for {rep_path}"
            )

        rgb_hash = _compute_decoded_rgb_hash(rep_rgb, expected_width, expected_height)
        return rgb_hash, expected_width, expected_height


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f".tmp_{os.getpid()}_{id(payload)}")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f".tmp_{os.getpid()}_{abs(hash(text))}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def prepare_train_image_revision(
    dataset: str | Path,
    baseline: str | Path,
    review: str | Path,
    output: str | Path,
    root: Path | None = None,
) -> dict[str, Any]:
    """Materialize an immutable train image geometry candidate revision."""
    workspace_root_raw = (Path.cwd() if root is None else Path(root)).absolute()
    _check_no_symlinks(workspace_root_raw, "workspace root")
    workspace_root = workspace_root_raw.resolve()
    datasets_root = (workspace_root / "datasets").resolve()

    parent_raw = (workspace_root / dataset).absolute() if not Path(dataset).is_absolute() else Path(dataset).absolute()
    baseline_raw = (workspace_root / baseline).absolute() if not Path(baseline).is_absolute() else Path(baseline).absolute()
    review_raw = (workspace_root / review).absolute() if not Path(review).is_absolute() else Path(review).absolute()
    out_dir_raw = (workspace_root / output).absolute() if not Path(output).is_absolute() else Path(output).absolute()

    _check_no_symlinks(parent_raw, "parent dataset")
    _check_no_symlinks(baseline_raw, "frozen baseline dataset")
    _check_no_symlinks(review_raw, "review patch")
    _check_no_symlinks(out_dir_raw, "output directory")

    parent_path = parent_raw.resolve()
    baseline_path = baseline_raw.resolve()
    review_path = review_raw.resolve()
    out_dir = out_dir_raw.resolve()

    if not parent_path.is_dir():
        raise FileNotFoundError(f"Parent dataset directory not found: {parent_path}")
    if not baseline_path.is_dir():
        raise FileNotFoundError(f"Frozen baseline directory not found: {baseline_path}")
    if not review_path.is_file():
        raise FileNotFoundError(f"Review patch file not found: {review_path}")

    # Output directory validation
    try:
        out_dir.relative_to(datasets_root)
    except ValueError as exc:
        raise ValueError(f"Output directory must be located under datasets root ({datasets_root}): {out_dir}") from exc

    if out_dir == datasets_root:
        raise ValueError("Output directory cannot be datasets root itself")
    if out_dir == parent_path or out_dir == baseline_path:
        raise ValueError("Output directory cannot collide with parent or baseline")
    if out_dir.is_relative_to(parent_path) or parent_path.is_relative_to(out_dir):
        raise ValueError("Output directory cannot nest inside or contain parent dataset")
    if out_dir.is_relative_to(baseline_path) or baseline_path.is_relative_to(out_dir):
        raise ValueError("Output directory cannot nest inside or contain baseline dataset")
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    # 1. Validate parent dataset against frozen baseline using existing lineage validator
    parent_lineage = validate_training_dataset(parent_path, baseline_path)

    # 2. Preflight parent manifest and review patch before any writes
    parent_manifest_path = parent_path / "manifest.json"
    parent_manifest_sha = sha256_file(parent_manifest_path)
    baseline_manifest_path = baseline_path / "manifest.json"
    baseline_manifest_sha = sha256_file(baseline_manifest_path)

    parent_manifest: list[dict[str, Any]] = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(parent_manifest, list) or not parent_manifest:
        raise ValueError("Parent manifest must be a non-empty JSON list")

    parent_rows_by_id: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(parent_manifest):
        rid = r.get("id")
        if not rid or not isinstance(rid, str) or not ID_PATTERN.match(rid):
            raise ValueError(f"Invalid id in parent manifest row {idx}: {rid!r}")
        if rid in parent_rows_by_id:
            raise ValueError(f"Duplicate id in parent manifest: {rid}")
        parent_rows_by_id[rid] = r

    raw_patch_bytes = review_path.read_bytes()
    raw_patch_sha = hashlib.sha256(raw_patch_bytes).hexdigest().lower()
    try:
        review_data = json.loads(raw_patch_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed review patch JSON: {exc}") from exc
    if not isinstance(review_data, dict):
        raise TypeError("Review JSON root must be an object")

    if type(review_data.get("version")) is not int or review_data.get("version") != 1:
        raise ValueError(f"Review patch version must be strict int 1, got {review_data.get('version')!r}")

    source_manifest_sha = _validate_hex64(review_data.get("source_manifest_sha256"), "source_manifest_sha256")
    if source_manifest_sha != parent_manifest_sha:
        raise ValueError(
            f"Review patch declared source_manifest_sha256 ({source_manifest_sha}) does not match parent manifest ({parent_manifest_sha})"
        )

    if review_data.get("review_state") != "candidate":
        raise ValueError(f"Review state must be 'candidate', got {review_data.get('review_state')!r}")

    records = review_data.get("records")
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("Review patch records must be a non-empty list")

    # Preflight review records
    reviewed_ids: set[str] = set()
    verified_records: dict[str, dict[str, Any]] = {}

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise TypeError(f"Record {idx} must be an object")

        rid = rec.get("image_id")
        if not rid or not isinstance(rid, str) or not ID_PATTERN.match(rid):
            raise ValueError(f"Record {idx} invalid image_id: {rid!r}")
        if rid in reviewed_ids:
            raise ValueError(f"Duplicate image_id in review patch: {rid}")
        reviewed_ids.add(rid)

        if rid not in parent_rows_by_id:
            raise ValueError(f"Record {rid} not found in parent manifest")

        parent_row = parent_rows_by_id[rid]
        if parent_row.get("split") != "train":
            raise ValueError(
                f"Record {rid} split is '{parent_row.get('split')}': geometry revisions strictly forbidden on Val/Test"
            )

        if rec.get("decision") != "approved_geometry_correction":
            raise ValueError(
                f"Record {rid} decision must be 'approved_geometry_correction', got {rec.get('decision')!r}"
            )

        reason = rec.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Record {rid} requires non-empty reason")

        old_sha = _validate_hex64(rec.get("old_image_sha256"), f"records[{idx}].old_image_sha256")
        if old_sha != parent_row.get("sha256"):
            raise ValueError(f"Record {rid} old_image_sha256 does not match parent manifest")

        lbl_sha = _validate_hex64(rec.get("label_sha256"), f"records[{idx}].label_sha256")
        if lbl_sha != parent_row.get("label_sha256"):
            raise ValueError(f"Record {rid} label_sha256 does not match parent manifest")

        rep_path_str = rec.get("replacement_image")
        if not isinstance(rep_path_str, str) or not rep_path_str.strip():
            raise ValueError(f"Record {rid} missing replacement_image path")
        rep_path = Path(rep_path_str)
        if not rep_path.is_absolute():
            raise ValueError(f"Record {rid} replacement_image must be an absolute path: {rep_path}")
        _check_no_symlinks(rep_path, f"replacement_image {rid}")
        if not rep_path.is_file():
            raise FileNotFoundError(f"Record {rid} replacement_image not found: {rep_path}")
        if rep_path.suffix.lower() not in ALLOWED_IMAGE_EXTS:
            raise ValueError(f"Record {rid} replacement_image extension disallowed: {rep_path.suffix}")

        rep_sha = _validate_hex64(rec.get("replacement_sha256"), f"records[{idx}].replacement_sha256")
        actual_rep_sha = sha256_file(rep_path)
        if actual_rep_sha != rep_sha:
            raise ValueError(f"Record {rid} replacement file sha256 mismatch: {actual_rep_sha} != {rep_sha}")
        if actual_rep_sha == old_sha:
            raise ValueError(f"Record {rid} replacement image has identical sha256 to old image")

        orig_path_str = rec.get("original_image")
        if not isinstance(orig_path_str, str) or not orig_path_str.strip():
            raise ValueError(f"Record {rid} missing original_image path")
        orig_path = Path(orig_path_str)
        if not orig_path.is_absolute():
            raise ValueError(f"Record {rid} original_image must be an absolute path: {orig_path}")
        _check_no_symlinks(orig_path, f"original_image {rid}")
        if not orig_path.is_file():
            raise FileNotFoundError(f"Record {rid} original_image not found: {orig_path}")
        if orig_path.suffix.lower() not in ALLOWED_IMAGE_EXTS:
            raise ValueError(f"Record {rid} original_image extension disallowed: {orig_path.suffix}")

        orig_sha = _validate_hex64(rec.get("original_image_sha256"), f"records[{idx}].original_image_sha256")
        actual_orig_sha = sha256_file(orig_path)
        if actual_orig_sha != orig_sha:
            raise ValueError(f"Record {rid} original image sha256 mismatch: {actual_orig_sha} != {orig_sha}")

        expected_w = parent_row.get("width")
        expected_h = parent_row.get("height")
        if not isinstance(expected_w, int) or not isinstance(expected_h, int) or expected_w <= 0 or expected_h <= 0:
            parent_img_path = resolve_bounded_relative_path(parent_path, parent_row["image"], f"images/{parent_row['split']}", f"parent image {rid}")
            with Image.open(parent_img_path) as cur_img:
                expected_w, expected_h = cur_img.size

        # Decoded RGB crop match verification
        crop_xyxy = rec.get("crop_xyxy")
        rgb_hash, w, h = _validate_crop_strict(orig_path, rep_path, crop_xyxy, expected_w, expected_h)

        verified_records[rid] = {
            "record": rec,
            "rep_path": rep_path,
            "rep_sha": rep_sha,
            "orig_path": orig_path,
            "orig_sha": orig_sha,
            "crop_xyxy": list(crop_xyxy),
            "rgb_hash": rgb_hash,
            "width": w,
            "height": h,
        }

    # 3. Preflight all source manifest files before creating output dir
    for row in parent_manifest:
        split = row.get("split")
        img_p = resolve_bounded_relative_path(parent_path, row["image"], f"images/{split}", f"parent image {row['id']}")
        lbl_p = resolve_bounded_relative_path(parent_path, row["label"], f"labels/{split}", f"parent label {row['id']}")
        if not img_p.is_file():
            raise FileNotFoundError(f"Parent image missing: {img_p}")
        if not lbl_p.is_file():
            raise FileNotFoundError(f"Parent label missing: {lbl_p}")
        if sha256_file(img_p) != row["sha256"]:
            raise ValueError(f"Parent image hash mismatch for {row['id']}")
        if sha256_file(lbl_p) != row["label_sha256"]:
            raise ValueError(f"Parent label hash mismatch for {row['id']}")

    # 4. Create output directory structure
    for split in ("train", "val", "test"):
        (out_dir / f"images/{split}").mkdir(parents=True, exist_ok=True)
        (out_dir / f"labels/{split}").mkdir(parents=True, exist_ok=True)

    # 5. Materialize images and labels
    new_manifest_rows: list[dict[str, Any]] = []

    for row in parent_manifest:
        rid = row["id"]
        split = row["split"]
        src_lbl_file = resolve_bounded_relative_path(parent_path, row["label"], f"labels/{split}", f"source label {rid}")
        dst_lbl_file = resolve_bounded_relative_path(out_dir, row["label"], f"labels/{split}", f"destination label {rid}")

        # Copy label file independently (never hardlink)
        shutil.copy2(src_lbl_file, dst_lbl_file)
        if sha256_file(dst_lbl_file) != row["label_sha256"]:
            raise ValueError(f"Copied label corrupted for {rid}")

        src_img_file = resolve_bounded_relative_path(parent_path, row["image"], f"images/{split}", f"source image {rid}")
        dst_img_file = resolve_bounded_relative_path(out_dir, row["image"], f"images/{split}", f"destination image {rid}")

        if rid in verified_records:
            vinfo = verified_records[rid]
            # Changed train image: copy replacement image independently
            shutil.copy2(vinfo["rep_path"], dst_img_file)
            if sha256_file(dst_img_file) != vinfo["rep_sha"]:
                raise ValueError(f"Replacement image write corrupted for {rid}")

            new_row = copy.deepcopy(row)
            new_row["sha256"] = vinfo["rep_sha"]
            new_row["rgb_sha256"] = vinfo["rgb_hash"]
            new_row["rgb_hash"] = vinfo["rgb_hash"]
            new_row["width"] = vinfo["width"]
            new_row["height"] = vinfo["height"]
            new_row["geometry_revision"] = {
                "decision": "approved_geometry_correction",
                "reason": vinfo["record"]["reason"],
                "old_image_sha256": row["sha256"],
                "replacement_sha256": vinfo["rep_sha"],
                "original_image_sha256": vinfo["orig_sha"],
                "crop_xyxy": vinfo["crop_xyxy"],
                "verified_crop": True,
            }
            new_manifest_rows.append(new_row)
        else:
            # Unchanged image: try hardlink, fallback to copy2
            try:
                os.link(src_img_file, dst_img_file)
            except (OSError, PermissionError, NotImplementedError):
                shutil.copy2(src_img_file, dst_img_file)

            if sha256_file(dst_img_file) != row["sha256"]:
                raise ValueError(f"Copied image corrupted for {rid}")

            new_manifest_rows.append(copy.deepcopy(row))

    # 6. Write manifest.json
    manifest_out = out_dir / "manifest.json"
    _atomic_write_json(manifest_out, new_manifest_rows)
    new_manifest_sha = sha256_file(manifest_out)

    # 7. Write data.yaml with quoted absolute path
    data_yaml_text = (
        f"path: {json.dumps(out_dir.as_posix(), ensure_ascii=False)}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 2\n"
        "names:\n"
        "  0: hat\n"
        "  1: person\n"
    )
    _atomic_write_text(out_dir / "data.yaml", data_yaml_text)

    # 8. Copy / write statistics.json accurately (class counts unchanged)
    parent_stats_file = parent_path / "statistics.json"
    if parent_stats_file.is_file():
        stats_data = json.loads(parent_stats_file.read_text(encoding="utf-8"))
        _atomic_write_json(out_dir / "statistics.json", stats_data)

    # 9. Copy raw source patch and write image-review.json
    (out_dir / "image-review-source.json").write_bytes(raw_patch_bytes)

    image_review_payload = {
        "version": 1,
        "source_manifest_sha256": parent_manifest_sha,
        "review_patch_sha256": raw_patch_sha,
        "review_state": "candidate",
        "changed_train_pixel_images_count": len(verified_records),
        "records": [
            {
                "image_id": rid,
                "old_image_sha256": vinfo["record"]["old_image_sha256"],
                "replacement_image": str(vinfo["rep_path"].resolve()),
                "replacement_sha256": vinfo["rep_sha"],
                "label_sha256": vinfo["record"]["label_sha256"],
                "original_image": str(vinfo["orig_path"].resolve()),
                "original_image_sha256": vinfo["orig_sha"],
                "crop_xyxy": vinfo["crop_xyxy"],
                "rgb_hash": vinfo["rgb_hash"],
                "decision": vinfo["record"]["decision"],
                "reason": vinfo["record"]["reason"],
                "verified_crop": True,
            }
            for rid, vinfo in verified_records.items()
        ],
    }
    image_review_out = out_dir / "image-review.json"
    _atomic_write_json(image_review_out, image_review_payload)
    image_review_sha = sha256_file(image_review_out)

    # 10. Write summary.json and revision-summary.json
    train_count = sum(1 for r in new_manifest_rows if r["split"] == "train")
    val_count = sum(1 for r in new_manifest_rows if r["split"] == "val")
    test_count = sum(1 for r in new_manifest_rows if r["split"] == "test")
    total_count = len(new_manifest_rows)

    summary_payload = {
        "complete": True,
        "totalImages": total_count,
        "counts": {"train": train_count, "val": val_count, "test": test_count},
        "ratios": {
            "train": round(train_count / total_count, 4) if total_count else 0.0,
            "val": round(val_count / total_count, 4) if total_count else 0.0,
            "test": round(test_count / total_count, 4) if total_count else 0.0,
        },
        "manifestSha": new_manifest_sha,
        "parentManifestSha": parent_manifest_sha,
        "baselineManifestSha": baseline_manifest_sha,
    }
    _atomic_write_json(out_dir / "summary.json", summary_payload)

    revision_summary_payload = {
        "candidate": True,
        "revision_kind": "train_image_geometry_v1",
        "review_state": "candidate",
        "parent_dataset": str(parent_path),
        "parent_manifest_sha256": parent_manifest_sha,
        "source_manifest_sha256": baseline_manifest_sha,
        "image_review_sha256": image_review_sha,
        "review_patch_sha256": raw_patch_sha,
        "changed_train_pixel_images_count": len(verified_records),
        "changed_train_images_count": len(verified_records),
        "image_counts": {
            "train": train_count,
            "val": val_count,
            "test": test_count,
            "total": total_count,
        },
        "source_untouched": True,
        "untouched_val_test": True,
        "untouched_val_test_label_hashes": True,
        "untouched_val_test_image_hashes": True,
    }
    _atomic_write_json(out_dir / "revision-summary.json", revision_summary_payload)

    # Ensure parent dataset was not mutated
    if sha256_file(parent_manifest_path) != parent_manifest_sha:
        raise RuntimeError("Parent dataset manifest was mutated during revision generation")

    return {
        "datasetRoot": str(out_dir),
        "parentRoot": str(parent_path),
        "baselineRoot": str(baseline_path),
        "parentManifestSha256": parent_manifest_sha,
        "candidateManifestSha256": new_manifest_sha,
        "frozenManifestSha256": baseline_manifest_sha,
        "imageReviewSha256": image_review_sha,
        "reviewPatchSha256": raw_patch_sha,
        "changedTrainPixelImagesCount": len(verified_records),
        "parentLineage": parent_lineage,
    }


def validate_train_image_revision(
    dataset_path: Path,
    baseline_path: Path,
    summary: dict[str, Any],
    _seen: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Validate a candidate train image geometry revision against its parent and frozen baseline."""
    raw_dataset = Path(dataset_path)
    dataset_raw = raw_dataset if raw_dataset.is_absolute() else raw_dataset.absolute()
    _check_no_symlinks(dataset_raw, "candidate dataset")
    dataset_path = dataset_raw.resolve()

    raw_baseline = Path(baseline_path)
    baseline_raw = raw_baseline if raw_baseline.is_absolute() else raw_baseline.absolute()
    _check_no_symlinks(baseline_raw, "frozen baseline dataset")
    baseline_path = baseline_raw.resolve()

    datasets_root = baseline_path.parent.resolve()

    parent_dataset_str = summary.get("parent_dataset")
    if not isinstance(parent_dataset_str, str) or not parent_dataset_str.strip():
        raise ValueError("revision-summary missing parent_dataset")
    parent_raw = Path(parent_dataset_str) if Path(parent_dataset_str).is_absolute() else Path(parent_dataset_str).absolute()
    _check_no_symlinks(parent_raw, "parent dataset")
    parent_path = parent_raw.resolve()

    if not parent_path.is_dir():
        raise FileNotFoundError(f"Parent dataset not found: {parent_path}")

    if not parent_path.is_relative_to(datasets_root) or parent_path == datasets_root:
        raise ValueError(f"Parent dataset must be under datasets root ({datasets_root}): {parent_path}")
    if parent_path == dataset_path:
        raise ValueError("Parent dataset cannot be candidate dataset itself")

    # Validate summary flags
    if summary.get("candidate") is not True:
        raise ValueError("revision-summary candidate must be true")
    if summary.get("source_untouched") is not True:
        raise ValueError("revision-summary source_untouched must be true")
    if not (summary.get("untouched_val_test") is True or summary.get("untouched_val_test_label_hashes") is True):
        raise ValueError("revision-summary untouched_val_test must be true")

    parent_manifest_sha = _validate_hex64(summary.get("parent_manifest_sha256"), "parent_manifest_sha256")
    frozen_manifest_sha = _validate_hex64(summary.get("source_manifest_sha256"), "source_manifest_sha256")

    base_manifest_path = baseline_path / "manifest.json"
    if not base_manifest_path.is_file():
        raise FileNotFoundError(f"Baseline manifest not found: {base_manifest_path}")
    actual_base_manifest_sha = sha256_file(base_manifest_path)
    if actual_base_manifest_sha != frozen_manifest_sha:
        raise ValueError(
            f"revision-summary source_manifest_sha256 ({frozen_manifest_sha}) does not match baseline ({actual_base_manifest_sha})"
        )

    parent_manifest_path = parent_path / "manifest.json"
    if not parent_manifest_path.is_file():
        raise FileNotFoundError(f"Parent manifest not found: {parent_manifest_path}")
    actual_parent_manifest_sha = sha256_file(parent_manifest_path)
    if actual_parent_manifest_sha != parent_manifest_sha:
        raise ValueError(
            f"revision-summary parent_manifest_sha256 ({parent_manifest_sha}) does not match parent manifest ({actual_parent_manifest_sha})"
        )

    # Recursively validate parent against baseline
    parent_lineage = validate_training_dataset(parent_path, baseline_path, _seen=_seen)

    # Validate candidate required files
    manifest_path = dataset_path / "manifest.json"
    img_review_path = dataset_path / "image-review.json"
    source_patch_path = dataset_path / "image-review-source.json"
    data_yaml_path = dataset_path / "data.yaml"

    for p in (manifest_path, img_review_path, source_patch_path, data_yaml_path):
        _check_no_symlinks(p, f"candidate file {p.name}")
        if not p.is_file():
            raise FileNotFoundError(f"Required candidate file missing: {p}")

    # Validate data.yaml with PyYAML
    try:
        yaml_content = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed data.yaml: {exc}") from exc
    if not isinstance(yaml_content, dict):
        raise TypeError("data.yaml root must be a mapping")

    raw_yaml_path = yaml_content.get("path")
    if not isinstance(raw_yaml_path, str) or not raw_yaml_path.strip():
        raise ValueError("data.yaml path must be a non-empty string")

    yaml_target_raw = Path(raw_yaml_path)
    if not yaml_target_raw.is_absolute():
        raise ValueError(f"data.yaml path must be absolute: {raw_yaml_path}")
    _check_no_symlinks(yaml_target_raw, "data.yaml path")
    yaml_target_path = yaml_target_raw.resolve()

    if yaml_target_path != dataset_path:
        raise ValueError(
            f"data.yaml path ({yaml_target_path}) must match candidate dataset root ({dataset_path})"
        )

    if yaml_content.get("train") != "images/train":
        raise ValueError("data.yaml train split path must be 'images/train'")
    if yaml_content.get("val") != "images/val":
        raise ValueError("data.yaml val split path must be 'images/val'")
    if yaml_content.get("test") != "images/test":
        raise ValueError("data.yaml test split path must be 'images/test'")
    if yaml_content.get("nc") != 2:
        raise ValueError("data.yaml nc must be 2")
    if yaml_content.get("names") != {0: "hat", 1: "person"}:
        raise ValueError("data.yaml names must be {0: 'hat', 1: 'person'}")

    image_review_sha = _validate_hex64(summary.get("image_review_sha256"), "image_review_sha256")
    actual_img_review_sha = sha256_file(img_review_path)
    if actual_img_review_sha != image_review_sha:
        raise ValueError("image-review.json hash does not match revision-summary")

    review_patch_sha = _validate_hex64(summary.get("review_patch_sha256"), "review_patch_sha256")
    actual_source_patch_sha = sha256_file(source_patch_path)
    if actual_source_patch_sha != review_patch_sha:
        raise ValueError("image-review-source.json hash does not match revision-summary review_patch_sha256")

    # Validate image-review-source.json
    try:
        source_patch_data = json.loads(source_patch_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed image-review-source.json: {exc}") from exc
    if not isinstance(source_patch_data, dict):
        raise TypeError("image-review-source.json root must be an object")

    if type(source_patch_data.get("version")) is not int or source_patch_data.get("version") != 1:
        raise ValueError("image-review-source.json version must be strict int 1")
    if source_patch_data.get("review_state") != "candidate":
        raise ValueError("image-review-source.json review_state must be 'candidate'")
    if _validate_hex64(source_patch_data.get("source_manifest_sha256"), "image-review-source.source_manifest_sha256") != parent_manifest_sha:
        raise ValueError("image-review-source.json source_manifest_sha256 does not match parent manifest")

    source_records = source_patch_data.get("records")
    if not isinstance(source_records, list) or len(source_records) == 0:
        raise ValueError("image-review-source.json records must be a non-empty list")

    source_records_by_id: dict[str, dict[str, Any]] = {}
    for idx, srec in enumerate(source_records):
        if not isinstance(srec, dict):
            raise TypeError(f"image-review-source record {idx} must be a dict")
        s_id = srec.get("image_id")
        if not s_id or not isinstance(s_id, str) or not ID_PATTERN.match(s_id):
            raise ValueError(f"image-review-source record {idx} invalid image_id: {s_id!r}")
        if s_id in source_records_by_id:
            raise ValueError(f"Duplicate image_id in image-review-source records: {s_id}")
        source_records_by_id[s_id] = srec

    # Validate image-review.json
    try:
        review_data = json.loads(img_review_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed image-review.json: {exc}") from exc
    if not isinstance(review_data, dict):
        raise TypeError("image-review.json root must be an object")

    if type(review_data.get("version")) is not int or review_data.get("version") != 1:
        raise ValueError("image-review.json version must be strict int 1")
    if review_data.get("review_state") != "candidate":
        raise ValueError("image-review.json review_state must be 'candidate'")
    if _validate_hex64(review_data.get("source_manifest_sha256"), "image-review.source_manifest_sha256") != parent_manifest_sha:
        raise ValueError("image-review.json source_manifest_sha256 does not match parent manifest")
    if _validate_hex64(review_data.get("review_patch_sha256"), "image-review.review_patch_sha256") != review_patch_sha:
        raise ValueError("image-review.json review_patch_sha256 does not match revision-summary")

    records = review_data.get("records")
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("image-review.json records must be a non-empty list")

    expected_count = summary.get("changed_train_pixel_images_count")
    if not isinstance(expected_count, int) or expected_count != len(records):
        raise ValueError(f"image-review.json record count ({len(records)}) does not match summary ({expected_count})")

    records_by_id: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise TypeError(f"image-review record {idx} must be a dict")
        rid = rec.get("image_id")
        if not rid or not isinstance(rid, str) or not ID_PATTERN.match(rid):
            raise ValueError(f"Record {idx} invalid image_id: {rid!r}")
        if rid in records_by_id:
            raise ValueError(f"Duplicate image_id in image-review records: {rid}")
        if rec.get("decision") != "approved_geometry_correction":
            raise ValueError(f"Record {rid} decision must be 'approved_geometry_correction'")
        reason = rec.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Record {rid} requires non-empty reason")
        records_by_id[rid] = rec

    if set(source_records_by_id.keys()) != set(records_by_id.keys()):
        raise ValueError("image-review-source.json image IDs do not match image-review.json image IDs")

    for rid, irec in records_by_id.items():
        srec = source_records_by_id[rid]
        for field in (
            "image_id",
            "old_image_sha256",
            "replacement_sha256",
            "label_sha256",
            "original_image_sha256",
            "crop_xyxy",
            "decision",
            "reason",
        ):
            if srec.get(field) != irec.get(field):
                raise ValueError(
                    f"Record {rid} field {field!r} mismatch between image-review-source.json and image-review.json: "
                    f"{srec.get(field)!r} vs {irec.get(field)!r}"
                )
        s_orig = srec.get("original_image")
        i_orig = irec.get("original_image")
        if not isinstance(s_orig, str) or not isinstance(i_orig, str):
            raise ValueError(f"Record {rid} original_image must be a string in both review files")
        if Path(s_orig).resolve().as_posix() != Path(i_orig).resolve().as_posix():
            raise ValueError(
                f"Record {rid} original_image path mismatch between image-review-source.json and image-review.json: "
                f"{Path(s_orig).resolve().as_posix()} vs {Path(i_orig).resolve().as_posix()}"
            )

    # Load manifests
    parent_manifest: list[dict[str, Any]] = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    cand_manifest: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))

    if len(cand_manifest) != len(parent_manifest):
        raise ValueError(f"Manifest row count mismatch: {len(cand_manifest)} vs {len(parent_manifest)}")

    parent_ids = [r["id"] for r in parent_manifest]
    cand_ids = [r["id"] for r in cand_manifest]
    if cand_ids != parent_ids:
        raise ValueError("Manifest row order or IDs do not match parent manifest exactly")

    parent_by_id = {r["id"]: r for r in parent_manifest}
    matched_review_ids: set[str] = set()

    for cand_row in cand_manifest:
        rid = cand_row["id"]
        parent_row = parent_by_id[rid]
        split = parent_row["split"]

        # Validate bounded relative paths
        cand_img_path = resolve_bounded_relative_path(dataset_path, cand_row["image"], f"images/{split}", f"candidate image {rid}")
        cand_lbl_path = resolve_bounded_relative_path(dataset_path, cand_row["label"], f"labels/{split}", f"candidate label {rid}")
        parent_img_path = resolve_bounded_relative_path(parent_path, parent_row["image"], f"images/{split}", f"parent image {rid}")
        parent_lbl_path = resolve_bounded_relative_path(parent_path, parent_row["label"], f"labels/{split}", f"parent label {rid}")

        # Label bytes and hashes must ALWAYS be identical to parent (no label edits in geometry revision)
        cand_lbl_bytes = cand_lbl_path.read_bytes()
        parent_lbl_bytes = parent_lbl_path.read_bytes()
        if cand_lbl_bytes != parent_lbl_bytes:
            raise ValueError(f"Label bytes changed for {rid}: geometry revision forbids label edits")
        if sha256_file(cand_lbl_path) != cand_row["label_sha256"]:
            raise ValueError(f"Candidate label hash mismatch on disk for {rid}")
        if cand_row["label_sha256"] != parent_row["label_sha256"]:
            raise ValueError(f"Candidate manifest label_sha256 differs from parent for {rid}")

        # Invariant attributes
        for attr in ("split", "group", "image", "label", "width", "height", "class_counts"):
            if cand_row.get(attr) != parent_row.get(attr):
                raise ValueError(f"Row {rid} changed invariant attribute {attr!r} across manifests")

        # Holdout split checks (val, test)
        if split in ("val", "test"):
            if rid in records_by_id:
                raise ValueError(f"Holdout image {rid} ({split}) declared in review records; holdouts are frozen")
            if cand_row != parent_row:
                raise ValueError(f"Holdout row {rid} ({split}) differs from parent row")
            if sha256_file(cand_img_path) != parent_row["sha256"]:
                raise ValueError(f"Holdout image bytes changed on disk for {rid} ({split})")
            continue

        # Train split
        if split != "train":
            raise ValueError(f"Unknown split {split!r} for {rid}")

        if rid not in records_by_id:
            # Unreviewed train image must be completely unchanged
            if cand_row != parent_row:
                raise ValueError(f"Unreviewed train row {rid} differs from parent row")
            if sha256_file(cand_img_path) != parent_row["sha256"]:
                raise ValueError(f"Unreviewed train image bytes changed on disk for {rid}")
            continue

        # Reviewed train image
        matched_review_ids.add(rid)
        rec = records_by_id[rid]

        if _validate_hex64(rec.get("old_image_sha256"), f"rec {rid} old_image_sha256") != parent_row["sha256"]:
            raise ValueError(f"Review record old_image_sha256 mismatch for {rid}")
        if _validate_hex64(rec.get("label_sha256"), f"rec {rid} label_sha256") != parent_row["label_sha256"]:
            raise ValueError(f"Review record label_sha256 mismatch for {rid}")

        rep_sha = _validate_hex64(rec.get("replacement_sha256"), f"rec {rid} replacement_sha256")
        if cand_row["sha256"] != rep_sha:
            raise ValueError(f"Candidate manifest sha256 for {rid} does not match review replacement_sha256")
        if cand_row["sha256"] == parent_row["sha256"]:
            raise ValueError(f"Reviewed train image {rid} sha256 identical to parent (no change)")
        if sha256_file(cand_img_path) != rep_sha:
            raise ValueError(f"Candidate image bytes on disk do not match replacement_sha256 for {rid}")

        # Verify original image and replay crop match
        orig_img_str = rec.get("original_image")
        if not isinstance(orig_img_str, str) or not orig_img_str.strip():
            raise ValueError(f"Record {rid} missing original_image path")
        orig_path = Path(orig_img_str)
        if not orig_path.is_absolute():
            raise ValueError(f"Record {rid} original_image must be an absolute path: {orig_path}")
        _check_no_symlinks(orig_path, f"original_image {rid}")
        if not orig_path.is_file():
            raise FileNotFoundError(f"Record {rid} original_image not found: {orig_path}")

        orig_sha = _validate_hex64(rec.get("original_image_sha256"), f"rec {rid} original_image_sha256")
        if sha256_file(orig_path) != orig_sha:
            raise ValueError(f"Record {rid} original_image sha256 mismatch on disk")

        # Replay crop verification
        crop_xyxy = rec.get("crop_xyxy")
        exp_w = parent_row["width"]
        exp_h = parent_row["height"]
        rgb_hash, w, h = _validate_crop_strict(orig_path, cand_img_path, crop_xyxy, exp_w, exp_h)

        if cand_row.get("rgb_sha256") != rgb_hash or cand_row.get("rgb_hash") != rgb_hash:
            raise ValueError(f"Candidate manifest rgb hash mismatch for {rid}")

        # Check geometry_revision metadata on row and enforce exact row reconstruction
        expected_row = copy.deepcopy(parent_row)
        expected_row["sha256"] = rep_sha
        expected_row["rgb_sha256"] = rgb_hash
        expected_row["rgb_hash"] = rgb_hash
        expected_row["geometry_revision"] = {
            "decision": "approved_geometry_correction",
            "reason": rec["reason"],
            "old_image_sha256": parent_row["sha256"],
            "replacement_sha256": rep_sha,
            "original_image_sha256": orig_sha,
            "crop_xyxy": list(crop_xyxy),
            "verified_crop": True,
        }
        if cand_row != expected_row:
            raise ValueError(f"Candidate manifest row for {rid} does not match expected row reconstruction")

    if len(matched_review_ids) != len(records_by_id):
        raise ValueError(
            f"Review records count ({len(records_by_id)}) did not match actual changed Train rows ({len(matched_review_ids)})"
        )

    cand_manifest_sha = sha256_file(manifest_path)
    return {
        "datasetRoot": str(dataset_path),
        "baselineRoot": str(baseline_path),
        "isBaseline": False,
        "baselineManifestSha256": parent_lineage.get("baselineManifestSha256"),
        "parentManifestSha256": parent_manifest_sha,
        "candidateManifestSha256": cand_manifest_sha,
        "imageRevisionSha256": review_patch_sha,
        "changedTrainPixelImagesCount": len(records),
        "changedTrainImagesCount": parent_lineage.get("changedTrainImagesCount", 0),
        "changedBoxesCount": parent_lineage.get("changedBoxesCount", 0),
        "classTransitions": parent_lineage.get("classTransitions", {"0_to_1": 0, "1_to_0": 0}),
        "parentLineage": parent_lineage,
        "revisionKind": "train_image_geometry_v1",
    }


def main(argv: list[str] | None = None) -> int:
    # Keep diagnostics readable on Windows consoles that use a narrow code page.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="backslashreplace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Path to parent dataset directory")
    parser.add_argument("--baseline", default="datasets/shwd_reviewed_v11", help="Path to frozen baseline")
    parser.add_argument("--review", required=True, help="Path to review patch JSON")
    parser.add_argument("--output", required=True, help="Path to candidate output directory")
    parser.add_argument("--root", type=Path, default=None, help="Workspace root directory")

    args = parser.parse_args(argv)

    try:
        res = prepare_train_image_revision(
            dataset=args.dataset,
            baseline=args.baseline,
            review=args.review,
            output=args.output,
            root=args.root,
        )
        print("Train image revision candidate created successfully:")
        print(f"  Output: {res['datasetRoot']}")
        print(f"  Parent: {args.dataset} ({res['parentManifestSha256'][:16]}...)")
        print(f"  Changed train pixel images: {res['changedTrainPixelImagesCount']}")
        print(f"  Candidate manifest SHA: {res['candidateManifestSha256']}")
        return 0
    except Exception as exc:
        print(f"Error preparing train image revision: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
