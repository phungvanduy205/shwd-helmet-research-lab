"""Loader and validator for offline YOLO train mining targets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _is_64_lower_hex(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val) == 64
        and val == val.lower()
        and all(c in "0123456789abcdef" for c in val)
    )


def load_mined_targets(
    mining_dir: Path | str,
    dataset_dir: Path | str,
    manifest_sha256: str,
    rows: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load and validate mined error targets from an offline mining run.

    Guarantees:
    - Rejects path traversal and symlinks in mining input files.
    - Validates completed full-train mining provenance and identical checkpoint digests.
    - Matches dataset manifest before/after digests and absolute dataset path.
    - Validates each error against Train row metadata, disk hashes, and inherited YOLO labels.
    - Rejects heldout/unknown images, duplicate error IDs or image line numbers, and invalid classes.
    - Returns mapped targets by parent image ID and mining metadata.
    """
    try:
        from scripts.prepare_train_context_crops import (
            _inside,
            _reject_symlinks,
            parse_yolo_label,
            sha256_file,
        )
    except ModuleNotFoundError:
        from prepare_train_context_crops import (
            _inside,
            _reject_symlinks,
            parse_yolo_label,
            sha256_file,
        )

    mining_dir_p = Path(mining_dir)
    if ".." in mining_dir_p.parts:
        raise ValueError(f"Path traversal detected in mining directory: {mining_dir}")
    _reject_symlinks(mining_dir_p)
    resolved_mining_dir = mining_dir_p.resolve()
    if not resolved_mining_dir.is_dir():
        raise FileNotFoundError(f"Mining directory not found: {resolved_mining_dir}")

    dataset_dir_p = Path(dataset_dir)
    if ".." in dataset_dir_p.parts:
        raise ValueError(f"Path traversal detected in dataset directory: {dataset_dir}")
    _reject_symlinks(dataset_dir_p)
    resolved_dataset_dir = dataset_dir_p.resolve()
    if not resolved_dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {resolved_dataset_dir}")

    summary_path = _inside(resolved_mining_dir / "summary.json", resolved_mining_dir)
    errors_path = _inside(resolved_mining_dir / "errors.jsonl", resolved_mining_dir)
    if not summary_path.is_file():
        raise FileNotFoundError(f"Mining summary file not found: {summary_path}")
    if not errors_path.is_file():
        raise FileNotFoundError(f"Mining errors file not found: {errors_path}")

    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary_data, dict):
        raise ValueError("Mining summary must be a JSON object")

    if summary_data.get("status") != "completed":
        raise ValueError(f"Mining status must be 'completed', got {summary_data.get('status')!r}")

    if summary_data.get("is_train_mining") is not True:
        raise ValueError(f"Mining is_train_mining must be True, got {summary_data.get('is_train_mining')!r}")

    model = summary_data.get("model")
    if model not in ("yolov8", "yolo11"):
        raise ValueError(f"Mining model must be 'yolov8' or 'yolo11', got {model!r}")

    if summary_data.get("limit") is not None:
        raise ValueError(f"Mining limit must be None for full-train mining, got {summary_data.get('limit')!r}")

    train_rows = [r for r in rows if isinstance(r, dict) and r.get("split") == "train"]
    train_count = len(train_rows)

    proc_images = summary_data.get("processed_images")
    tot_train_images = summary_data.get("total_train_images")
    if (
        type(proc_images) is not int
        or type(proc_images) is bool
        or proc_images != train_count
        or type(tot_train_images) is not int
        or type(tot_train_images) is bool
        or tot_train_images != train_count
    ):
        raise ValueError(
            f"Mining train image counts ({proc_images}, {tot_train_images}) do not match Train rows ({train_count})"
        )

    m_before = summary_data.get("dataset_manifest_sha256_before")
    m_after = summary_data.get("dataset_manifest_sha256_after")
    if not _is_64_lower_hex(m_before) or not _is_64_lower_hex(m_after):
        raise ValueError("Mining summary manifest SHA256 before/after must be exact 64 lower hex")
    if m_before != m_after or m_before != manifest_sha256.lower():
        raise ValueError(
            f"Mining manifest SHA mismatch: before={m_before}, after={m_after}, expected={manifest_sha256.lower()}"
        )

    w_before = summary_data.get("weights_sha256_before")
    w_after = summary_data.get("weights_sha256_after")
    if not _is_64_lower_hex(w_before) or not _is_64_lower_hex(w_after):
        raise ValueError("Mining summary weights SHA256 before/after must be exact 64 lower hex")
    if w_before != w_after:
        raise ValueError(f"Mining checkpoint weights SHA mismatch: before={w_before}, after={w_after}")

    summary_ds = (
        summary_data.get("dataset")
        or summary_data.get("dataset_dir")
        or summary_data.get("dataset_root")
        or summary_data.get("source_dataset")
    )
    if not isinstance(summary_ds, str):
        raise ValueError("Mining summary missing dataset path")
    if Path(summary_ds).resolve() != resolved_dataset_dir:
        raise ValueError(
            f"Mining summary dataset path {summary_ds} does not match dataset_dir {resolved_dataset_dir}"
        )

    train_by_id = {r["id"]: r for r in train_rows}
    all_row_ids = {r.get("id"): r.get("split") for r in rows if isinstance(r, dict) and "id" in r}

    seen_error_ids: set[str] = set()
    seen_image_lines: set[tuple[str, int]] = set()
    targets_by_parent: dict[str, list[dict[str, Any]]] = {}

    errors_text = errors_path.read_text(encoding="utf-8")
    for line_idx, raw_line in enumerate(errors_text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            err = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON at {errors_path}:{line_idx}") from exc
        if not isinstance(err, dict):
            raise ValueError(f"Error row at {errors_path}:{line_idx} must be an object")

        error_id = err.get("error_id")
        if not isinstance(error_id, str) or not error_id:
            raise ValueError(f"Missing or invalid error_id at {errors_path}:{line_idx}")
        if error_id in seen_error_ids:
            raise ValueError(f"Duplicate error_id {error_id!r} at {errors_path}:{line_idx}")
        seen_error_ids.add(error_id)

        reason = err.get("reason")
        if reason not in ("missed_head", "wrong_class"):
            raise ValueError(f"Invalid reason {reason!r} for error {error_id} at {errors_path}:{line_idx}")

        image_id = err.get("image_id")
        if not isinstance(image_id, str) or not image_id:
            raise ValueError(f"Missing image_id for error {error_id}")
        if image_id not in train_by_id:
            split_found = all_row_ids.get(image_id)
            if split_found in ("val", "test"):
                raise ValueError(f"Error {error_id} references heldout image {image_id} (split={split_found})")
            raise ValueError(f"Error {error_id} references unknown image {image_id}")

        parent_row = train_by_id[image_id]

        line_num = err.get("line_number")
        if type(line_num) is not int or type(line_num) is bool or line_num < 1:
            raise ValueError(f"line_number for error {error_id} must be a strict positive int, got {line_num!r}")

        img_line_key = (image_id, line_num)
        if img_line_key in seen_image_lines:
            raise ValueError(f"Duplicate error for image {image_id} line {line_num}")
        seen_image_lines.add(img_line_key)

        gt_cls = err.get("gt_class_id")
        if type(gt_cls) is not int or type(gt_cls) is bool or gt_cls not in (0, 1):
            raise ValueError(f"gt_class_id for error {error_id} must be strict 0 or 1, got {gt_cls!r}")

        image_rel = err.get("image_rel")
        if not isinstance(image_rel, str) or Path(image_rel).as_posix() != Path(parent_row["image"]).as_posix():
            raise ValueError(
                f"image_rel mismatch for error {error_id}: declared {image_rel!r}, row has {parent_row['image']!r}"
            )

        err_img_sha = err.get("image_sha256")
        err_lbl_sha = err.get("label_sha256")
        if not isinstance(err_img_sha, str) or err_img_sha.lower() != parent_row["sha256"].lower():
            raise ValueError(f"image_sha256 mismatch for error {error_id}")
        if not isinstance(err_lbl_sha, str) or err_lbl_sha.lower() != parent_row["label_sha256"].lower():
            raise ValueError(f"label_sha256 mismatch for error {error_id}")

        actual_img = _inside(resolved_dataset_dir / parent_row["image"], resolved_dataset_dir)
        actual_lbl = _inside(resolved_dataset_dir / parent_row["label"], resolved_dataset_dir)
        if sha256_file(actual_img).lower() != err_img_sha.lower():
            raise ValueError(f"Actual image bytes on disk do not match error hash for {error_id}")
        if sha256_file(actual_lbl).lower() != err_lbl_sha.lower():
            raise ValueError(f"Actual label bytes on disk do not match error hash for {error_id}")

        boxes, _ = parse_yolo_label(actual_lbl)
        box_match = None
        for b in boxes:
            if b.get("line_number") == line_num:
                box_match = b
                break
        if box_match is None:
            raise ValueError(f"Line number {line_num} not found in {actual_lbl} for error {error_id}")
        if box_match["cls"] != gt_cls:
            raise ValueError(
                f"Class mismatch for error {error_id} at line {line_num}: declared {gt_cls}, actual {box_match['cls']}"
            )

        targets_by_parent.setdefault(image_id, []).append({
            "error_id": error_id,
            "reason": reason,
            "image_id": image_id,
            "image_rel": image_rel,
            "line_number": line_num,
            "image_sha256": err_img_sha.lower(),
            "label_sha256": err_lbl_sha.lower(),
            "gt_class_id": gt_cls,
        })

    metadata = {
        "miningSummarySha256": sha256_file(summary_path),
        "miningErrorsSha256": sha256_file(errors_path),
        "miningModel": model,
        "checkpointSha256": w_before.lower(),
        "sourceManifestSha256": manifest_sha256.lower(),
        "targetPolicy": "mined_small_heads_missed_or_wrong_class",
        "processedImages": proc_images,
        "totalTrainImages": tot_train_images,
    }

    return targets_by_parent, metadata
