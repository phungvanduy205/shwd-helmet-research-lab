"""Pure planning and provenance checks for train-only SHWD balancing."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


EXPECTED_CLASSES = {0: "hat", 1: "person"}
DEFAULT_COUNTS = {"train": 7000, "val": 1500, "test": 1500}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _inside(path: Path, root: Path) -> Path:
    resolved = path.resolve(strict=False)
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"Path escapes dataset root: {path}") from exc
    return resolved


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _row_count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _validate_label(label_path: Path, expected: dict[str, Any]) -> dict[int, int]:
    counts = {0: 0, 1: 0}
    text = label_path.read_text(encoding="utf-8")
    for line_number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        fields = raw.split()
        if len(fields) != 5:
            raise ValueError(f"Invalid label fields at {label_path}:{line_number}")
        try:
            cls_float = _finite(fields[0], "class")
        except ValueError as exc:
            raise ValueError(f"Invalid class at {label_path}:{line_number}") from exc
        if cls_float not in (0.0, 1.0) or not cls_float.is_integer():
            raise ValueError(f"Invalid class at {label_path}:{line_number}")
        cls = int(cls_float)
        coords = [_finite(v, "coordinate") for v in fields[1:]]
        x, y, width, height = coords
        if width <= 0 or height <= 0 or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"Invalid normalized box at {label_path}:{line_number}")
        if x - width / 2 < -1e-6 or x + width / 2 > 1.000001 or y - height / 2 < -1e-6 or y + height / 2 > 1.000001:
            raise ValueError(f"Box edges exceed normalized image at {label_path}:{line_number}")
        counts[cls] += 1
    if not isinstance(expected, dict) or set(expected) != {"0", "1"}:
        raise ValueError(f"Invalid class_counts for {label_path}")
    declared = {int(k): _row_count(v, f"class_counts[{k}]") for k, v in expected.items()}
    if declared != counts:
        raise ValueError(f"Label counts disagree for {label_path}: declared={declared}, actual={counts}")
    return counts


def build_plan(
    dataset: Path,
    weights: Path,
    model: str,
    *,
    expected_counts: dict[str, int] | None = None,
    source_dataset: Path | None = None,
) -> dict[str, Any]:
    dataset = Path(dataset).resolve()
    weights = Path(weights).resolve()
    expected = dict(DEFAULT_COUNTS if expected_counts is None else expected_counts)
    if set(expected) != set(DEFAULT_COUNTS) or any(type(v) is not int or v < 1 for v in expected.values()):
        raise ValueError("All three expected split counts must be positive integers")
    if model not in ("yolov8", "yolo11"):
        raise ValueError("model must be yolov8 or yolo11")
    if not dataset.is_dir():
        raise FileNotFoundError(dataset)
    manifest_path = dataset / "manifest.json"
    data_path = dataset / "data.yaml"
    if not manifest_path.is_file() or not data_path.is_file():
        raise FileNotFoundError("Dataset requires manifest.json and data.yaml")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    manifest_sha = sha256_file(manifest_path)

    if source_dataset is None:
        resolved_source_dataset = dataset
        source_manifest_path = manifest_path
        source_data_path = data_path
        source_manifest_sha = manifest_sha
    else:
        resolved_source_dataset = Path(source_dataset).resolve()
        if not resolved_source_dataset.is_dir():
            raise FileNotFoundError(f"Source dataset directory not found: {resolved_source_dataset}")
        source_manifest_path = resolved_source_dataset / "manifest.json"
        source_data_path = resolved_source_dataset / "data.yaml"
        if not source_manifest_path.is_file() or not source_data_path.is_file():
            raise FileNotFoundError("Source dataset requires manifest.json and data.yaml")
        source_manifest_sha = sha256_file(source_manifest_path)

    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest.json must contain a non-empty list")

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    seen_labels: set[str] = set()
    seen_hashes: dict[str, str] = {}
    seen_rgb: dict[str, str] = {}
    seen_groups: dict[str, str] = {}
    split_counts = {key: 0 for key in ("train", "val", "test")}
    train_rows: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Manifest rows must be objects")
        row_id = row.get("id")
        split = row.get("split")
        image_rel = row.get("image")
        label_rel = row.get("label")
        if not isinstance(row_id, str) or not row_id or row_id in seen_ids:
            raise ValueError("Manifest ids must be non-empty and unique")
        if split not in split_counts:
            raise ValueError(f"Invalid split: {split!r}")
        if not isinstance(image_rel, str) or not isinstance(label_rel, str):
            raise ValueError("Manifest image and label paths are required")
        image_parts = image_rel.replace("\\", "/").split("/")
        label_parts = label_rel.replace("\\", "/").split("/")
        if len(image_parts) != 3 or len(label_parts) != 3 or image_parts[:2] != ["images", split] or label_parts[:2] != ["labels", split]:
            raise ValueError("Image/label path does not match its declared split")
        image = _inside(dataset / image_rel, dataset)
        label = _inside(dataset / label_rel, dataset)
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing image or label for {row_id}")
        key = image.as_posix().lower()
        label_key = label.as_posix().lower()
        if key in seen_paths or label_key in seen_labels:
            raise ValueError(f"Duplicate image or label path: {image_rel}")
        stem_key = (image.stem.lower(), label.stem.lower())
        if stem_key[0] != stem_key[1]:
            raise ValueError(f"Image and label stems differ for {row_id}")
        digest = row.get("sha256")
        label_digest = row.get("label_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or digest.lower() != sha256_file(image):
            raise ValueError(f"Image SHA mismatch for {row_id}")
        if not isinstance(label_digest, str) or len(label_digest) != 64 or label_digest.lower() != sha256_file(label):
            raise ValueError(f"Label SHA mismatch for {row_id}")
        digest = digest.lower()
        if digest in seen_hashes and seen_hashes[digest] != split:
            raise ValueError(f"Image bytes cross split boundary: {row_id}")
        rgb = row.get("rgb_hash")
        if isinstance(rgb, str) and rgb:
            if rgb in seen_rgb and seen_rgb[rgb] != split:
                raise ValueError(f"Declared RGB hash crosses split boundary: {row_id}")
            seen_rgb[rgb] = split
        group = row.get("group")
        if isinstance(group, str) and group:
            if group in seen_groups and seen_groups[group] != split:
                raise ValueError(f"Group crosses split boundary: {group}")
            seen_groups[group] = split
        seen_ids.add(row_id)
        seen_paths.add(key)
        seen_labels.add(label_key)
        seen_hashes[digest] = split
        split_counts[split] += 1
        if split == "train":
            train_rows.append(row)

    if split_counts != expected:
        raise ValueError(f"Unexpected split counts: {split_counts}, expected={expected}")

    base_paths: list[str] = []
    sampled_paths: list[str] = []
    original_totals = {"0": 0, "1": 0}
    sampled_totals = {"0": 0, "1": 0}
    repeated = 0
    for row in sorted(train_rows, key=lambda item: item["id"]):
        image = _inside(dataset / row["image"], dataset)
        label = _inside(dataset / row["label"], dataset)
        counts = _validate_label(label, row.get("class_counts", {}))
        base = image.as_posix()
        base_paths.append(base)
        sampled_paths.append(base)
        for cls in (0, 1):
            original_totals[str(cls)] += counts[cls]
            sampled_totals[str(cls)] += counts[cls]
        if counts[0] > 0:
            sampled_paths.append(base)
            repeated += 1
            sampled_totals["0"] += counts[0]
            sampled_totals["1"] += counts[1]

    metadata_path = weights.parent.parent / "shwd-run.json"
    if not metadata_path.is_file():
        raise ValueError("Source checkpoint must have a sibling shwd-run.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("completed") is not True or metadata.get("model") != model or metadata.get("variant") != "n":
        raise ValueError("Source checkpoint metadata is incomplete or has the wrong model")
    if metadata.get("datasetManifestSha256") != source_manifest_sha or metadata.get("split") != "train":
        raise ValueError("Source checkpoint is not trained on the current frozen dataset")
    recorded_root = Path(str(metadata.get("datasetRoot", ""))).resolve()
    if recorded_root != resolved_source_dataset or not metadata.get("trainingSettings", {}).get("data"):
        raise ValueError("Source checkpoint dataset lineage is not current")
    recorded_data = Path(str(metadata["trainingSettings"]["data"])).resolve()
    if recorded_data != source_data_path:
        raise ValueError("Source checkpoint data.yaml lineage is not current")
    if metadata.get("sourceWeights") or metadata.get("resume") or metadata.get("resumeEvents"):
        raise ValueError("Resumed or chained checkpoints are not accepted as a clean source")

    if resolved_source_dataset != dataset:
        from scripts.training_dataset_revision import validate_training_dataset

        lineage = validate_training_dataset(dataset, resolved_source_dataset)
        if not isinstance(lineage, dict):
            raise ValueError("validate_training_dataset must return a dict")
        if lineage.get("candidateManifestSha256") != manifest_sha:
            raise ValueError("Candidate manifest SHA does not match lineage validation")
        if lineage.get("baselineManifestSha256") != source_manifest_sha:
            raise ValueError("Source dataset manifest SHA does not match lineage validation")

    return {
        "model": model,
        "ontology": {"0": "hat", "1": "person"},
        "datasetRoot": str(dataset),
        "datasetManifestSha256": manifest_sha,
        "sourceDatasetRoot": str(resolved_source_dataset),
        "sourceDatasetManifestSha256": source_manifest_sha,
        "sourceWeights": str(weights),
        "sourceWeightsSha256": sha256_file(weights),
        "splitCounts": split_counts,
        "trainRowCount": len(base_paths),
        "oversampledTrainRowCount": len(sampled_paths),
        "repeatedImageCount": repeated,
        "originalClassCounts": original_totals,
        "sampledClassCounts": sampled_totals,
        "baseTrainPaths": base_paths,
        "sampledTrainPaths": sampled_paths,
    }
