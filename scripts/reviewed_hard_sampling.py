"""Fail-closed reviewed hard sampling for YOLOv8n and YOLO11n on SHWD."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HEX64_PATTERN = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_MODELS = {"yolov8", "yolo11"}
REQUIRED_REVIEW_KEYS = {
    "schemaVersion",
    "datasetManifestSha256",
    "sourceWeightsSha256",
    "reviewedIds",
    "approvedIds",
    "excludeIds",
    "extraRepeats",
    "decisions",
}
REQUIRED_DECISION_KEYS = {"id", "approvedForTraining", "reason"}


def sha256_file(path: str | Path) -> str:
    """Compute sha256 hex digest of a file in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _validate_hex64(value: object, field_name: str) -> str:
    if type(value) is not str or not HEX64_PATTERN.match(value):
        raise ValueError(f"{field_name} must be a 64-character lowercase hex string")
    return value


def _validate_id_list(values: object, field_name: str) -> list[str]:
    if type(values) is not list:
        raise TypeError(f"{field_name} must be a list of strings")
    for item in values:
        if type(item) is not str or not item.strip():
            raise ValueError(f"{field_name} entries must be non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate IDs found in {field_name}")
    return values


def build_reviewed_plan(
    review_path: str | Path,
    dataset_root: str | Path,
    base_plan: dict,
    expected_source_hashes: dict[str, str],
) -> dict:
    """Build a fail-closed hard-sampling plan using reviewed train candidates.

    Starts from ALL base_plan['baseTrainPaths'] unchanged.
    Appends approved train image paths exactly extraRepeats times in deterministic manifest order.
    Never trains on crops, holdouts (val/test), or unreviewed candidates.
    Never mutates base_plan or input review JSON.
    """
    if type(base_plan) is not dict:
        raise TypeError("base_plan must be a dictionary")
    if "datasetManifestSha256" not in base_plan or "baseTrainPaths" not in base_plan:
        raise ValueError("base_plan missing datasetManifestSha256 or baseTrainPaths")
    _validate_hex64(base_plan["datasetManifestSha256"], "base_plan['datasetManifestSha256']")
    if type(base_plan["baseTrainPaths"]) is not list:
        raise TypeError("base_plan['baseTrainPaths'] must be a list")

    if type(expected_source_hashes) is not dict or set(expected_source_hashes.keys()) != EXPECTED_MODELS:
        raise ValueError(f"expected_source_hashes must have keys {EXPECTED_MODELS}")
    for model_name, model_hash in expected_source_hashes.items():
        _validate_hex64(model_hash, f"expected_source_hashes['{model_name}']")

    rev_file = Path(review_path).resolve()
    if not rev_file.is_file():
        raise FileNotFoundError(f"Review file not found: {review_path}")
    review_sha256 = sha256_file(rev_file)

    review = json.loads(rev_file.read_text(encoding="utf-8"))
    if type(review) is not dict:
        raise TypeError("Review root must be a JSON object")

    if set(review.keys()) != REQUIRED_REVIEW_KEYS:
        raise ValueError(f"Review schema keys mismatch: expected {REQUIRED_REVIEW_KEYS}, got {set(review.keys())}")

    if type(review["schemaVersion"]) is not int or review["schemaVersion"] != 1:
        raise ValueError("schemaVersion must be integer 1")

    review_manifest_sha = _validate_hex64(review["datasetManifestSha256"], "datasetManifestSha256")
    if review_manifest_sha != base_plan["datasetManifestSha256"]:
        raise ValueError("Review datasetManifestSha256 does not match base plan")

    review_source_hashes = review["sourceWeightsSha256"]
    if type(review_source_hashes) is not dict or set(review_source_hashes.keys()) != EXPECTED_MODELS:
        raise ValueError(f"sourceWeightsSha256 must have keys {EXPECTED_MODELS}")
    for model_name, model_hash in review_source_hashes.items():
        _validate_hex64(model_hash, f"sourceWeightsSha256['{model_name}']")
    if review_source_hashes != expected_source_hashes:
        raise ValueError("sourceWeightsSha256 does not match expected active model hashes")

    extra_repeats = review["extraRepeats"]
    if type(extra_repeats) is not int or extra_repeats < 1 or extra_repeats > 3:
        raise ValueError("extraRepeats must be an integer between 1 and 3")

    reviewed_ids = _validate_id_list(review["reviewedIds"], "reviewedIds")
    approved_ids = _validate_id_list(review["approvedIds"], "approvedIds")
    exclude_ids = _validate_id_list(review["excludeIds"], "excludeIds")

    if len(approved_ids) < 1:
        raise ValueError("At least 1 candidate must be approved in approvedIds")

    reviewed_set = set(reviewed_ids)
    approved_set = set(approved_ids)
    exclude_set = set(exclude_ids)

    if not approved_set.isdisjoint(exclude_set):
        raise ValueError("approvedIds and excludeIds must be disjoint")
    if approved_set | exclude_set != reviewed_set:
        raise ValueError("approvedIds and excludeIds must partition reviewedIds exactly")

    decisions = review["decisions"]
    if type(decisions) is not list:
        raise TypeError("decisions must be a list")

    dec_ids: set[str] = set()
    for idx, dec in enumerate(decisions):
        if type(dec) is not dict:
            raise TypeError(f"decisions[{idx}] must be a dict")
        if set(dec.keys()) != REQUIRED_DECISION_KEYS:
            raise ValueError(f"decisions[{idx}] must have keys {REQUIRED_DECISION_KEYS}")
        d_id = dec["id"]
        if type(d_id) is not str or not d_id.strip():
            raise ValueError(f"decisions[{idx}]['id'] must be a non-empty string")
        if d_id in dec_ids:
            raise ValueError(f"Duplicate decision for ID: {d_id}")
        dec_ids.add(d_id)

        d_approved = dec["approvedForTraining"]
        if type(d_approved) is not bool:
            raise TypeError(f"decisions[{idx}]['approvedForTraining'] must be strict bool")

        d_reason = dec["reason"]
        if type(d_reason) is not str or not d_reason.strip():
            raise ValueError(f"decisions[{idx}]['reason'] must be a non-empty string")

        if d_approved is True:
            if d_id not in approved_set or d_id in exclude_set:
                raise ValueError(f"Decision for {d_id} is True but ID is not in approvedIds")
        else:
            if d_id not in exclude_set or d_id in approved_set:
                raise ValueError(f"Decision for {d_id} is False but ID is not in excludeIds")

    if dec_ids != reviewed_set:
        raise ValueError("decisions IDs must exactly equal reviewedIds")

    dataset_root_path = Path(dataset_root).resolve()
    if not dataset_root_path.is_dir():
        raise FileNotFoundError(f"Dataset root directory not found: {dataset_root}")

    manifest_file = (dataset_root_path / "manifest.json").resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_file}")

    manifest_sha = sha256_file(manifest_file)
    if manifest_sha != base_plan["datasetManifestSha256"]:
        raise ValueError("Dataset manifest SHA on disk does not match base plan")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if type(manifest) is not list or len(manifest) == 0:
        raise ValueError("Dataset manifest must be a non-empty list of rows")

    manifest_ids: list[str] = []
    train_rows: list[dict] = []
    holdout_ids: set[str] = set()
    for row in manifest:
        if type(row) is not dict or "id" not in row or "split" not in row or "image" not in row:
            raise ValueError("Manifest row missing required fields (id, split, image)")
        rid = row["id"]
        if type(rid) is not str or not rid.strip():
            raise ValueError("Manifest row id must be a non-empty string")
        manifest_ids.append(rid)
        split = row["split"]
        if split == "train":
            train_rows.append(row)
        else:
            holdout_ids.add(rid)

    if len(manifest_ids) != len(set(manifest_ids)):
        raise ValueError("Manifest IDs must be unique")

    train_ids = {r["id"] for r in train_rows}

    for cand_id in reviewed_set:
        if cand_id not in train_ids:
            if cand_id in holdout_ids:
                raise ValueError(f"Holdout image {cand_id} cannot be reviewed or trained on")
            raise ValueError(f"Candidate ID {cand_id} is unknown to dataset manifest")

    train_images_dir = (dataset_root_path / "images/train").resolve()
    val_images_dir = (dataset_root_path / "images/val").resolve()
    test_images_dir = (dataset_root_path / "images/test").resolve()

    manifest_train_path_to_id: dict[str, str] = {}
    for r in train_rows:
        img_rel = r["image"]
        if type(img_rel) is not str or not img_rel.strip():
            raise ValueError(f"Manifest row {r['id']} has invalid image path")
        if any(part == ".." for part in Path(img_rel).parts):
            raise ValueError(f"Manifest row {r['id']} contains path traversal")
        img_full = (dataset_root_path / img_rel).resolve()
        if not img_full.is_relative_to(train_images_dir):
            raise ValueError(f"Manifest train image {img_rel} is outside images/train")
        manifest_train_path_to_id[str(img_full).lower()] = r["id"]

    base_paths = base_plan["baseTrainPaths"]
    if len(base_paths) != len(train_rows):
        raise ValueError(
            f"baseTrainPaths count ({len(base_paths)}) does not match train split count ({len(train_rows)})"
        )
    if len(set(base_paths)) != len(base_paths):
        raise ValueError("baseTrainPaths contains duplicates")

    base_id_to_original_path: dict[str, str] = {}
    seen_canonical_base: set[str] = set()

    for p in base_paths:
        if type(p) is not str or not p.strip():
            raise ValueError("baseTrainPaths elements must be non-empty strings")
        candidate = Path(p)
        if candidate.is_symlink():
            raise ValueError(f"Base train path cannot be a symlink: {p}")
        resolved_p = candidate.resolve()
        if not resolved_p.is_file():
            raise FileNotFoundError(f"Base train path does not exist on disk: {p}")
        if not resolved_p.is_relative_to(train_images_dir):
            raise ValueError(f"Base train path is outside images/train: {p}")
        if resolved_p.is_relative_to(val_images_dir) or resolved_p.is_relative_to(test_images_dir):
            raise ValueError(f"Holdout path found in baseTrainPaths: {p}")
        if "crop" in resolved_p.name.lower() or any("crop" in part.lower() for part in resolved_p.parts):
            raise ValueError(f"Crop image detected in baseTrainPaths: {p}")

        canonical_key = str(resolved_p).lower()
        if canonical_key in seen_canonical_base:
            raise ValueError(f"Duplicate resolved path in baseTrainPaths: {p}")
        seen_canonical_base.add(canonical_key)

        if canonical_key not in manifest_train_path_to_id:
            raise ValueError(f"Base train path does not correspond to any manifest train row: {p}")
        row_id = manifest_train_path_to_id[canonical_key]
        base_id_to_original_path[row_id] = p

    if len(base_id_to_original_path) != len(train_rows):
        raise ValueError("baseTrainPaths does not have one-to-one correspondence to manifest train rows")

    train_paths = list(base_paths)
    approved_manifest_rows = [r for r in manifest if r.get("split") == "train" and r["id"] in approved_set]
    approved_paths = [base_id_to_original_path[r["id"]] for r in approved_manifest_rows]

    for _ in range(extra_repeats):
        train_paths.extend(approved_paths)

    return {
        "trainPaths": train_paths,
        "reviewSha256": review_sha256,
        "datasetManifestSha256": review_manifest_sha,
        "approvedIds": [r["id"] for r in approved_manifest_rows],
        "repeatedImages": len(approved_manifest_rows),
        "extraRepeats": extra_repeats,
        "effectiveTrainRows": len(train_paths),
    }


__all__ = ["build_reviewed_plan", "sha256_file"]
