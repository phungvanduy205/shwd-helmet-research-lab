"""Deterministic offline train-only context crop augmentation builder for SHWD.

Preserves all frozen originals and appends derived context crops from TRAIN ONLY.
Refuses path traversal, symlinks, and invalid bounding boxes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image

FROZEN_MANIFEST_SHA256 = "fa9bada692f2020edb6de63d2ac2a95b781eba5e063797ce1c2707b01e4c545c"
DEFAULT_COUNTS = {"train": 7000, "val": 1500, "test": 1500}
EXPECTED_CLASSES = {0: "hat", 1: "person"}
MAX_TARGET_PROJECTED_MIN_SIDE = 32.0  # px at full-frame imgsz 960
MIN_ENLARGEMENT = 1.3
DEFAULT_MIN_CROP_SIDE = 128
IMGSZ_FULL = 960
SCALE_FRACTIONS = (0.50, 0.625, 0.75)
CENTER_OFFSETS = (-0.25, 0.0, 0.25)


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_symlinks(path: Path) -> None:
    curr = path
    while True:
        if curr.is_symlink():
            raise ValueError(f"Symlinks are refused: {path}")
        parent = curr.parent
        if parent == curr:
            break
        curr = parent


def _inside(path: Path, root: Path) -> Path:
    if ".." in path.parts:
        raise ValueError(f"Path escapes dataset root: {path}")
    _reject_symlinks(path)
    _reject_symlinks(root)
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


def parse_yolo_label(
    label_path: Path, expected_counts: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    counts = {0: 0, 1: 0}
    boxes: list[dict[str, Any]] = []
    text = label_path.read_text(encoding="utf-8")
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Invalid label fields at {label_path}:{line_number}")
        try:
            cls_float = _finite(fields[0], "class")
        except ValueError as exc:
            raise ValueError(f"Invalid class at {label_path}:{line_number}") from exc
        if cls_float not in (0.0, 1.0) or not cls_float.is_integer():
            raise ValueError(f"Invalid class {cls_float} at {label_path}:{line_number}")
        cls = int(cls_float)
        coords = [_finite(v, "coordinate") for v in fields[1:]]
        x, y, w, h = coords
        if w <= 0 or h <= 0 or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"Invalid normalized box at {label_path}:{line_number}")
        if (
            x - w / 2 < -1e-6
            or x + w / 2 > 1.000001
            or y - h / 2 < -1e-6
            or y + h / 2 > 1.000001
        ):
            raise ValueError(f"Box edges exceed normalized image at {label_path}:{line_number}")
        counts[cls] += 1
        boxes.append({
            "cls": cls,
            "xc": x,
            "yc": y,
            "w": w,
            "h": h,
            "line_number": line_number,
        })
    if expected_counts is not None:
        if not isinstance(expected_counts, dict) or set(expected_counts) != {"0", "1"}:
            raise ValueError(f"Invalid class_counts format for {label_path}")
        declared = {int(k): _row_count(v, f"class_counts[{k}]") for k, v in expected_counts.items()}
        if declared != counts:
            raise ValueError(
                f"Label counts disagree for {label_path}: declared={declared}, actual={counts}"
            )
    return boxes, counts


def validate_source_dataset(
    dataset_dir: Path | str,
    *,
    expected_manifest_sha256: str | None = None,
    expected_counts: dict[str, int] | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, int]]:
    dataset_dir_path = Path(dataset_dir)
    if ".." in dataset_dir_path.parts:
        raise ValueError(f"Path traversal detected in dataset root: {dataset_dir_path}")
    _reject_symlinks(dataset_dir_path)

    dataset_dir = dataset_dir_path.resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    if dataset_dir.is_symlink():
        raise ValueError(f"Dataset root must not be a symlink: {dataset_dir}")

    manifest_path_raw = dataset_dir_path / "manifest.json"
    data_path_raw = dataset_dir_path / "data.yaml"
    _reject_symlinks(manifest_path_raw)
    _reject_symlinks(data_path_raw)

    manifest_path = dataset_dir / "manifest.json"
    data_path = dataset_dir / "data.yaml"
    if not manifest_path.is_file() or not data_path.is_file():
        raise FileNotFoundError("Dataset requires manifest.json and data.yaml")
    if manifest_path.is_symlink() or data_path.is_symlink():
        raise ValueError("Symlinks are refused for manifest or data.yaml")

    manifest_sha = sha256_file(manifest_path)
    if expected_manifest_sha256 is not None:
        if manifest_sha.lower() != expected_manifest_sha256.lower():
            raise ValueError(
                f"Dataset manifest SHA256 mismatch: expected {expected_manifest_sha256}, got {manifest_sha}"
            )

    expected = dict(DEFAULT_COUNTS if expected_counts is None else expected_counts)
    if set(expected) != {"train", "val", "test"} or any(
        type(v) is not int or v < 1 for v in expected.values()
    ):
        raise ValueError("Expected split counts must be positive integers for train, val, test")

    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest.json must contain a non-empty list")

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    seen_labels: set[str] = set()
    seen_hashes: dict[str, str] = {}
    seen_rgb: dict[str, str] = {}
    seen_groups: dict[str, str] = {}
    split_counts = {k: 0 for k in ("train", "val", "test")}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Manifest rows must be objects")
        row_id = row.get("id")
        split = row.get("split")
        image_rel = row.get("image")
        label_rel = row.get("label")
        if not isinstance(row_id, str) or not row_id or row_id in seen_ids:
            raise ValueError(f"Manifest ids must be non-empty and unique: {row_id}")
        if "/" in row_id or "\\" in row_id or ".." in row_id:
            raise ValueError(f"Invalid row id: {row_id}")
        if split not in split_counts:
            raise ValueError(f"Invalid split: {split!r}")
        if not isinstance(image_rel, str) or not isinstance(label_rel, str):
            raise ValueError(f"Manifest image and label paths are required for {row_id}")

        for part in Path(image_rel).parts:
            if part == "..":
                raise ValueError(f"Path traversal detected in image: {image_rel}")
        for part in Path(label_rel).parts:
            if part == "..":
                raise ValueError(f"Path traversal detected in label: {label_rel}")

        image_parts = image_rel.replace("\\", "/").split("/")
        label_parts = label_rel.replace("\\", "/").split("/")
        if (
            len(image_parts) != 3
            or len(label_parts) != 3
            or image_parts[:2] != ["images", split]
            or label_parts[:2] != ["labels", split]
        ):
            raise ValueError(f"Image/label path does not match its declared split for {row_id}")

        image = _inside(dataset_dir / image_rel, dataset_dir)
        label = _inside(dataset_dir / label_rel, dataset_dir)
        if image.is_symlink() or label.is_symlink():
            raise ValueError(f"Symlinks are refused: {image_rel} or {label_rel}")
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing image or label for {row_id}")

        key = image.as_posix().lower()
        label_key = label.as_posix().lower()
        if key in seen_paths or label_key in seen_labels:
            raise ValueError(f"Duplicate image or label path: {image_rel}")
        if image.stem.lower() != label.stem.lower():
            raise ValueError(f"Image and label stems differ for {row_id}")

        digest = row.get("sha256")
        label_digest = row.get("label_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or digest.lower() != sha256_file(image):
            raise ValueError(f"Image SHA mismatch for {row_id}")
        if (
            not isinstance(label_digest, str)
            or len(label_digest) != 64
            or label_digest.lower() != sha256_file(label)
        ):
            raise ValueError(f"Label SHA mismatch for {row_id}")

        digest_lower = digest.lower()
        if digest_lower in seen_hashes and seen_hashes[digest_lower] != split:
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

        # Validate label contents and match against declared class_counts
        parse_yolo_label(label, row.get("class_counts"))

        # Verify width and height
        row_w = row.get("width")
        row_h = row.get("height")
        if not isinstance(row_w, int) or not isinstance(row_h, int) or row_w <= 0 or row_h <= 0:
            raise ValueError(f"Invalid dimensions in manifest for {row_id}")

        with Image.open(image) as im:
            actual_w, actual_h = im.size
        if actual_w != row_w or actual_h != row_h:
            raise ValueError(
                f"Image dimension mismatch for {row_id}: manifest specifies ({row_w}, {row_h}), actual image is ({actual_w}, {actual_h})"
            )

        seen_ids.add(row_id)
        seen_paths.add(key)
        seen_labels.add(label_key)
        seen_hashes[digest_lower] = split
        split_counts[split] += 1

    if split_counts != expected:
        raise ValueError(f"Unexpected split counts: {split_counts}, expected={expected}")

    return manifest_sha, rows, split_counts


def prepare_boxes_for_image(
    boxes: list[dict[str, Any]], width: int, height: int, imgsz: int = IMGSZ_FULL
) -> tuple[list[dict[str, Any]], set[int]]:
    prepared: list[dict[str, Any]] = []
    small_target_indices: set[int] = set()
    s_full = float(imgsz) / float(max(width, height))

    for idx, b in enumerate(boxes):
        w_px = b["w"] * width
        h_px = b["h"] * height
        xc_px = b["xc"] * width
        yc_px = b["yc"] * height
        x1_px = xc_px - w_px / 2.0
        y1_px = yc_px - h_px / 2.0
        x2_px = xc_px + w_px / 2.0
        y2_px = yc_px + h_px / 2.0
        proj_min_side = min(w_px, h_px) * s_full

        is_small = proj_min_side <= (MAX_TARGET_PROJECTED_MIN_SIDE + 1e-6)
        if is_small:
            small_target_indices.add(idx)

        prepared.append({
            "index": idx,
            "cls": b["cls"],
            "px_xc": xc_px,
            "px_yc": yc_px,
            "px_w": w_px,
            "px_h": h_px,
            "px_x1": x1_px,
            "px_y1": y1_px,
            "px_x2": x2_px,
            "px_y2": y2_px,
            "proj_side": proj_min_side,
            "is_small": is_small,
        })

    return prepared, small_target_indices


def evaluate_crop_window(
    window: tuple[int, int, int, int],
    width: int,
    height: int,
    prepared_boxes: list[dict[str, Any]],
    small_target_indices: set[int],
) -> dict[str, Any] | None:
    """Evaluate crop window against all heads in parent image.

    CRITICAL rule:
    If any annotated head has positive area intersection with the window but
    is NOT fully contained, the window is rejected.
    Window must contain at least one small target head and must not be empty.
    """
    cx1, cy1, cx2, cy2 = window
    side_w = cx2 - cx1
    side_h = cy2 - cy1
    if side_w != side_h or side_w < 1:
        return None
    s = side_w

    eps_intersect = 1e-5
    eps_contain = 1e-4

    retained_boxes: list[dict[str, Any]] = []
    retained_target_count = 0
    counts = {0: 0, 1: 0}

    for b in prepared_boxes:
        ix1 = max(b["px_x1"], float(cx1))
        ix2 = min(b["px_x2"], float(cx2))
        iy1 = max(b["px_y1"], float(cy1))
        iy2 = min(b["px_y2"], float(cy2))

        inter_w = max(0.0, ix2 - ix1)
        inter_h = max(0.0, iy2 - iy1)

        has_positive_intersection = (inter_w > eps_intersect and inter_h > eps_intersect)
        if not has_positive_intersection:
            # Completely outside or zero-area edge touch
            continue

        is_fully_inside = (
            b["px_x1"] >= float(cx1) - eps_contain
            and b["px_x2"] <= float(cx2) + eps_contain
            and b["px_y1"] >= float(cy1) - eps_contain
            and b["px_y2"] <= float(cy2) + eps_contain
        )

        if not is_fully_inside:
            # Partial intersection -> reject entire window
            return None

        # Fully contained: transform normalized coordinates using crop origin and size
        xc_crop = (b["px_xc"] - float(cx1)) / float(s)
        yc_crop = (b["px_yc"] - float(cy1)) / float(s)
        w_crop = b["px_w"] / float(s)
        h_crop = b["px_h"] / float(s)

        w_crop = min(1.0, max(1e-6, w_crop))
        h_crop = min(1.0, max(1e-6, h_crop))
        xc_crop = min(1.0 - w_crop / 2.0, max(w_crop / 2.0, xc_crop))
        yc_crop = min(1.0 - h_crop / 2.0, max(h_crop / 2.0, yc_crop))

        cls = b["cls"]
        counts[cls] += 1
        retained_boxes.append({
            "cls": cls,
            "xc": xc_crop,
            "yc": yc_crop,
            "w": w_crop,
            "h": h_crop,
        })
        if b["index"] in small_target_indices:
            retained_target_count += 1

    if retained_target_count < 1 or len(retained_boxes) == 0:
        return None

    return {
        "window": {"x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2, "width": s, "height": s},
        "retained_boxes": retained_boxes,
        "retained_target_count": retained_target_count,
        "class_counts": counts,
    }


def find_candidate_crops_for_image(
    parent_row: dict[str, Any],
    raw_boxes: list[dict[str, Any]],
    *,
    min_crop_side: int = DEFAULT_MIN_CROP_SIDE,
    min_enlargement: float = MIN_ENLARGEMENT,
    imgsz: int = IMGSZ_FULL,
    target_line_numbers: set[int] | None = None,
) -> list[dict[str, Any]]:
    if isinstance(min_crop_side, bool) or not isinstance(min_crop_side, int) or min_crop_side <= 0:
        raise ValueError(f"min_crop_side must be a positive integer, got {min_crop_side!r}")
    width = parent_row["width"]
    height = parent_row["height"]
    min_dim = min(width, height)
    max_dim = max(width, height)

    if min_dim < min_crop_side:
        return []

    if target_line_numbers is not None:
        if not isinstance(target_line_numbers, set):
            raise ValueError(f"target_line_numbers must be a set, got {type(target_line_numbers).__name__}")
        existing_lines = {b.get("line_number") for b in raw_boxes if "line_number" in b}
        for ln in target_line_numbers:
            if type(ln) is not int or type(ln) is bool or ln <= 0:
                raise ValueError(f"target_line_numbers must contain positive integers, got {ln!r}")
            if ln not in existing_lines:
                raise ValueError(f"target line {ln} does not exist in raw_boxes")
        if not target_line_numbers:
            return []

    prepared_boxes, small_target_indices = prepare_boxes_for_image(
        raw_boxes, width, height, imgsz=imgsz
    )

    if target_line_numbers is not None:
        small_target_indices = {
            idx for idx in small_target_indices
            if raw_boxes[idx].get("line_number") in target_line_numbers
        }

    if not small_target_indices:
        return []

    valid_sides: set[int] = set()
    for frac in SCALE_FRACTIONS:
        s = int(round(frac * min_dim))
        s = max(s, min_crop_side)
        s = min(s, min_dim)
        if s >= min_crop_side and s <= min_dim:
            enlargement = float(max_dim) / float(s)
            if enlargement >= (min_enlargement - 1e-6):
                valid_sides.add(s)

    if not valid_sides:
        return []

    sorted_sides = sorted(valid_sides)

    # Deterministically order targets by projected size (smallest first), bounded to 20
    small_targets = [
        prepared_boxes[idx]
        for idx in sorted(small_target_indices, key=lambda i: (prepared_boxes[i]["proj_side"], i))
    ][:20]

    evaluated_windows: set[tuple[int, int, int]] = set()
    candidate_crops: list[dict[str, Any]] = []

    for s in sorted_sides:
        for target in small_targets:
            tx = target["px_xc"]
            ty = target["px_yc"]
            for dy in CENTER_OFFSETS:
                for dx in CENTER_OFFSETS:
                    cx1 = int(round(tx - s / 2.0 + dx * s))
                    cy1 = int(round(ty - s / 2.0 + dy * s))
                    cx1 = max(0, min(cx1, width - s))
                    cy1 = max(0, min(cy1, height - s))
                    win_key = (cx1, cy1, s)
                    if win_key in evaluated_windows:
                        continue
                    evaluated_windows.add(win_key)

                    cx2 = cx1 + s
                    cy2 = cy1 + s
                    res = evaluate_crop_window(
                        (cx1, cy1, cx2, cy2), width, height, prepared_boxes, small_target_indices
                    )
                    if res is None:
                        continue

                    seed_str = f"context_crop:{parent_row['id']}:{parent_row['sha256']}:{cx1}:{cy1}:{s}"
                    rank_hash = hashlib.sha256(seed_str.encode("utf-8")).hexdigest()

                    res["parent_id"] = parent_row["id"]
                    res["parent_row"] = parent_row
                    res["rank_hash"] = rank_hash
                    res["enlargement"] = float(max_dim) / float(s)
                    candidate_crops.append(res)

    return candidate_crops


def select_best_crop_per_parent(
    parent_id: str, candidate_crops: list[dict[str, Any]]
) -> dict[str, Any] | None:
    if not candidate_crops:
        return None

    def _sort_key(item: dict[str, Any]) -> tuple:
        counts = item["class_counts"]
        has_0 = 1 if counts.get(0, 0) > 0 else 0
        return (
            -has_0,
            -item["retained_target_count"],
            -len(item["retained_boxes"]),
            item["rank_hash"],
        )

    return sorted(candidate_crops, key=_sort_key)[0]


def rank_and_select_crops(
    parent_best_crops: list[dict[str, Any]],
    limit: int,
    is_mining: bool = False,
    max_derived_nohat_ratio: float | None = None,
) -> list[dict[str, Any]]:
    if limit <= 0 or not parent_best_crops:
        return []

    if max_derived_nohat_ratio is not None:
        if (
            type(max_derived_nohat_ratio) is bool
            or not isinstance(max_derived_nohat_ratio, (int, float))
            or not math.isfinite(max_derived_nohat_ratio)
            or max_derived_nohat_ratio <= 0
        ):
            raise ValueError(
                f"max_derived_nohat_ratio must be a finite positive numeric value, got {max_derived_nohat_ratio!r}"
            )
        if not is_mining:
            raise ValueError("max_derived_nohat_ratio is only valid in mining mode (is_mining=True)")

        hat_crops = [
            c for c in parent_best_crops
            if int(c["class_counts"].get(0, 0)) > 0
        ]
        nohat_crops = [
            c for c in parent_best_crops
            if int(c["class_counts"].get(0, 0)) == 0
        ]

        # Deterministic order by -retained_target_count, rank_hash
        def _sort_key(item: dict[str, Any]) -> tuple:
            return (-item["retained_target_count"], item["rank_hash"])

        sorted_hat = sorted(hat_crops, key=_sort_key)
        sorted_nohat = sorted(nohat_crops, key=_sort_key)

        if not sorted_hat:
            return []

        selected: list[dict[str, Any]] = sorted_hat[:limit]
        total_c0 = sum(int(c["class_counts"].get(0, 0)) for c in selected)
        total_c1 = sum(int(c["class_counts"].get(1, 0)) for c in selected)

        # If selected hat-containing crops alone violate budget, fail closed
        max_allowed_c1 = max_derived_nohat_ratio * float(total_c0)
        if float(total_c1) > max_allowed_c1 + 1e-9:
            raise ValueError(
                f"Selected hat-containing crops alone have class 1 count ({total_c1}) "
                f"exceeding budget ({max_allowed_c1:.2f} for {total_c0} hat objects at ratio {max_derived_nohat_ratio})"
            )

        if len(selected) < limit:
            for c in sorted_nohat:
                if len(selected) >= limit:
                    break
                c1 = int(c["class_counts"].get(1, 0))
                if float(total_c1 + c1) <= max_allowed_c1 + 1e-9:
                    selected.append(c)
                    total_c1 += c1

        return selected

    def _priority(item: dict[str, Any]) -> tuple:
        counts = item["class_counts"]
        has_0 = 1 if counts.get(0, 0) > 0 else 0
        if is_mining:
            return (-item["retained_target_count"], -has_0, item["rank_hash"])
        group = 0 if has_0 > 0 else 1
        return (group, item["rank_hash"])

    sorted_crops = sorted(parent_best_crops, key=_priority)
    return sorted_crops[:limit]


def build_context_crops(
    dataset_dir: Path | str,
    output_dir: Path | str,
    *,
    limit: int = 1000,
    dry_run: bool = False,
    expected_manifest_sha256: str | None = FROZEN_MANIFEST_SHA256,
    expected_counts: dict[str, int] | None = None,
    min_crop_side: int = DEFAULT_MIN_CROP_SIDE,
    mining_dir: Path | str | None = None,
    max_derived_nohat_ratio: float | None = None,
) -> dict[str, Any]:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"limit must be a non-negative integer, got {limit!r}")
    if isinstance(min_crop_side, bool) or not isinstance(min_crop_side, int) or min_crop_side <= 0:
        raise ValueError(f"min_crop_side must be a positive integer, got {min_crop_side!r}")
    if max_derived_nohat_ratio is not None:
        if (
            type(max_derived_nohat_ratio) is bool
            or not isinstance(max_derived_nohat_ratio, (int, float))
            or not math.isfinite(max_derived_nohat_ratio)
            or max_derived_nohat_ratio <= 0
        ):
            raise ValueError(
                f"max_derived_nohat_ratio must be a finite positive numeric value, got {max_derived_nohat_ratio!r}"
            )
        if mining_dir is None:
            raise ValueError("max_derived_nohat_ratio is only valid when mining_dir is provided")

    dataset_dir_raw = Path(dataset_dir)
    output_dir_raw = Path(output_dir)

    if ".." in dataset_dir_raw.parts:
        raise ValueError(f"Path traversal detected in dataset root: {dataset_dir_raw}")
    if ".." in output_dir_raw.parts:
        raise ValueError(f"Path traversal detected in output root: {output_dir_raw}")

    _reject_symlinks(dataset_dir_raw)
    _reject_symlinks(output_dir_raw)

    dataset_dir = dataset_dir_raw.resolve()
    output_dir = output_dir_raw.resolve()

    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    if output_dir.is_symlink():
        raise ValueError(f"Symlinks are refused: {output_dir}")

    try:
        output_dir.relative_to(dataset_dir)
        raise ValueError(f"Output directory must be outside source dataset root: {output_dir}")
    except ValueError as err:
        if "Output directory must be outside" in str(err):
            raise

    try:
        dataset_dir.relative_to(output_dir)
        raise ValueError(f"Output directory cannot contain source dataset root: {output_dir}")
    except ValueError as err:
        if "Output directory cannot contain" in str(err):
            raise

    manifest_sha, rows, split_counts = validate_source_dataset(
        dataset_dir,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_counts=expected_counts,
    )

    mined_targets_by_parent: dict[str, list[dict[str, Any]]] | None = None
    mining_metadata: dict[str, Any] | None = None
    if mining_dir is not None:
        try:
            from scripts.mined_context_targets import load_mined_targets
        except ModuleNotFoundError:
            from mined_context_targets import load_mined_targets
        mined_targets_by_parent, mining_metadata = load_mined_targets(
            mining_dir=mining_dir,
            dataset_dir=dataset_dir,
            manifest_sha256=manifest_sha,
            rows=rows,
        )

    train_rows = [r for r in rows if r["split"] == "train"]
    sorted_train_rows = sorted(train_rows, key=lambda r: r["id"])

    original_train_totals = {0: 0, 1: 0}
    parent_best_crops: list[dict[str, Any]] = []

    for row in sorted_train_rows:
        label_path = dataset_dir / row["label"]
        raw_boxes, counts = parse_yolo_label(label_path, row.get("class_counts"))
        original_train_totals[0] += counts[0]
        original_train_totals[1] += counts[1]

        if mined_targets_by_parent is not None:
            if row["id"] not in mined_targets_by_parent:
                continue
            target_lines = {e["line_number"] for e in mined_targets_by_parent[row["id"]]}
            candidates = find_candidate_crops_for_image(
                row,
                raw_boxes,
                min_crop_side=min_crop_side,
                target_line_numbers=target_lines,
            )
        else:
            candidates = find_candidate_crops_for_image(
                row, raw_boxes, min_crop_side=min_crop_side
            )
        best = select_best_crop_per_parent(row["id"], candidates)
        if best is not None:
            parent_best_crops.append(best)

    selected_crops = rank_and_select_crops(
        parent_best_crops,
        limit,
        is_mining=(mining_metadata is not None),
        max_derived_nohat_ratio=max_derived_nohat_ratio,
    )

    derived_totals = {0: 0, 1: 0}
    for crop in selected_crops:
        counts = crop["class_counts"]
        derived_totals[0] += counts[0]
        derived_totals[1] += counts[1]

    combined_totals = {
        "0": original_train_totals[0] + derived_totals[0],
        "1": original_train_totals[1] + derived_totals[1],
    }

    warnings: list[str] = []
    if len(selected_crops) < limit:
        if max_derived_nohat_ratio is not None:
            warnings.append(
                f"Available valid context crops ({len(selected_crops)}) is less than requested limit ({limit}) "
                f"due to max_derived_nohat_ratio ({max_derived_nohat_ratio}) class-balance budget and strict non-clipping context constraints; "
                "reported truthfully without loosening rules or dropping annotations."
            )
        else:
            warnings.append(
                f"Available valid context crops ({len(selected_crops)}) is less than requested limit ({limit}) "
                "due to strict non-clipping and context constraints; reported truthfully without loosening rules."
            )

    summary: dict[str, Any] = {
        "status": "success",
        "datasetManifestSha256": manifest_sha,
        "sourceDatasetRoot": dataset_dir.as_posix(),
        "outputRoot": output_dir.as_posix(),
        "sourceSplitCounts": split_counts,
        "originalTrainImages": len(sorted_train_rows),
        "candidateParentsAvailable": len(parent_best_crops),
        "derivedCropImages": len(selected_crops),
        "totalTrainImages": len(sorted_train_rows) + len(selected_crops),
        "requestedLimit": limit,
        "labelsProvenance": "Labels inherited directly from parent annotations using geometric translation without semantic re-annotation.",
        "certificationNotice": "Labels inherited, semantic review not independently certified; no claim metrics increased or data fully reviewed.",
        "warnings": warnings,
        "classCounts": {
            "originalTrain": {"0": original_train_totals[0], "1": original_train_totals[1]},
            "derivedCrops": {"0": derived_totals[0], "1": derived_totals[1]},
            "combinedTrain": combined_totals,
        },
    }

    if mining_metadata is not None:
        summary["mining"] = mining_metadata

    if max_derived_nohat_ratio is not None:
        achieved_ratio = (
            float(derived_totals[1]) / float(derived_totals[0])
            if derived_totals[0] > 0
            else None
        )
        summary["samplingPolicy"] = "mining_balanced_nohat_budget"
        summary["maxDerivedNohatRatio"] = max_derived_nohat_ratio
        summary["achievedDerivedNohatPerHat"] = achieved_ratio
        summary["samplingNotice"] = (
            "Derived context crops are inherited augmentation rows subject to class-balance budget; "
            "they are not new independent dataset images and make no class-recall or precision claims."
        )

    if dry_run:
        return summary

    images_train = output_dir / "images" / "train"
    labels_train = output_dir / "labels" / "train"
    images_train.mkdir(parents=True, exist_ok=False)
    labels_train.mkdir(parents=True, exist_ok=False)

    crop_manifest_records: list[dict[str, Any]] = []

    for crop in selected_crops:
        parent_row = crop["parent_row"]
        parent_id = parent_row["id"]
        if parent_id.isascii():
            crop_id = f"crop_{parent_id}"
        else:
            id_hash = hashlib.sha256(parent_id.encode("utf-8")).hexdigest()[:16]
            crop_id = f"crop_{id_hash}"
        img_filename = f"{crop_id}.png"
        lbl_filename = f"{crop_id}.txt"

        img_path = images_train / img_filename
        lbl_path = labels_train / lbl_filename

        parent_img_path = dataset_dir / parent_row["image"]
        win = crop["window"]
        with Image.open(parent_img_path) as im:
            cropped = im.crop((win["x1"], win["y1"], win["x2"], win["y2"]))
            cropped.save(img_path, format="PNG")

        lbl_lines = []
        for b in crop["retained_boxes"]:
            lbl_lines.append(f"{b['cls']} {b['xc']:.6f} {b['yc']:.6f} {b['w']:.6f} {b['h']:.6f}")
        lbl_path.write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")

        crop_sha = sha256_file(img_path)
        crop_lbl_sha = sha256_file(lbl_path)

        reasons = [
            "contains_small_target_head",
            f"enlargement_{crop['enlargement']:.2f}_ge_1.3",
            "zero_partial_clipped_heads",
            "contains_class_0" if crop["class_counts"][0] > 0 else "nohat_only",
        ]

        crop_record: dict[str, Any] = {
            "id": crop_id,
            "source_id": parent_row["id"],
            "source_sha256": parent_row["sha256"],
            "source_label_sha256": parent_row["label_sha256"],
            "source_image": parent_row["image"],
            "source_label": parent_row["label"],
            "window": win,
            "image": f"images/train/{img_filename}",
            "label": f"labels/train/{lbl_filename}",
            "sha256": crop_sha,
            "label_sha256": crop_lbl_sha,
            "width": win["width"],
            "height": win["height"],
            "class_counts": {
                "0": crop["class_counts"][0],
                "1": crop["class_counts"][1],
            },
            "retained_target_count": crop["retained_target_count"],
            "reasons": reasons,
        }

        if mining_metadata is not None and mined_targets_by_parent is not None:
            parent_raw_boxes, _ = parse_yolo_label(dataset_dir / parent_row["label"])
            parent_prep_boxes, _ = prepare_boxes_for_image(
                parent_raw_boxes, parent_row["width"], parent_row["height"], imgsz=IMGSZ_FULL
            )
            eps_contain = 1e-4
            contained_error_ids = []
            parent_errors = mined_targets_by_parent.get(parent_row["id"], [])
            for err in parent_errors:
                ln = err["line_number"]
                for pb in parent_prep_boxes:
                    if parent_raw_boxes[pb["index"]]["line_number"] == ln:
                        is_small = pb["proj_side"] <= (MAX_TARGET_PROJECTED_MIN_SIDE + 1e-6)
                        is_inside = (
                            pb["px_x1"] >= float(win["x1"]) - eps_contain
                            and pb["px_x2"] <= float(win["x2"]) + eps_contain
                            and pb["px_y1"] >= float(win["y1"]) - eps_contain
                            and pb["px_y2"] <= float(win["y2"]) + eps_contain
                        )
                        if is_small and is_inside:
                            contained_error_ids.append(err["error_id"])
                        break
            crop_record["sourceMiningErrorIds"] = sorted(set(contained_error_ids))
            crop_record["targetPolicy"] = mining_metadata["targetPolicy"]
            crop_record["semanticReviewStatus"] = "pending"
            crop_record["labelsProvenance"] = "inherited"

        crop_manifest_records.append(crop_record)

    (output_dir / "crop-manifest.json").write_text(
        json.dumps(crop_manifest_records, indent=2), encoding="utf-8"
    )

    train_lines = [
        (dataset_dir / row["image"]).resolve().as_posix()
        for row in sorted_train_rows
    ]
    for rec in crop_manifest_records:
        train_lines.append((output_dir / rec["image"]).resolve().as_posix())

    (output_dir / "train.txt").write_text(
        "\n".join(train_lines) + "\n", encoding="utf-8"
    )

    val_dir = (dataset_dir / "images" / "val").resolve().as_posix()
    test_dir = (dataset_dir / "images" / "test").resolve().as_posix()
    train_txt_path = (output_dir / "train.txt").resolve().as_posix()

    yaml_text = (
        f"train: {json.dumps(train_txt_path)}\n"
        f"val: {json.dumps(val_dir)}\n"
        f"test: {json.dumps(test_dir)}\n"
        f"nc: 2\n"
        f'names: {{0: "hat", 1: "person"}}\n'
    )
    (output_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic offline train-only context crop augmentation builder for SHWD."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Path to source dataset root")
    parser.add_argument("--output", type=Path, required=True, help="Path to output directory (must not exist)")
    parser.add_argument("--limit", type=int, default=1000, help="Maximum number of derived crops (default: 1000)")
    parser.add_argument("--dry-run", action="store_true", help="Validate and calculate without writing directories/files")
    parser.add_argument(
        "--mining-dir",
        type=Path,
        default=None,
        help="Optional path to directory containing offline mining summary.json and errors.jsonl",
    )
    parser.add_argument(
        "--expected-manifest-sha256",
        type=str,
        default=FROZEN_MANIFEST_SHA256,
        help=f"Expected SHA256 of dataset manifest (default: {FROZEN_MANIFEST_SHA256})",
    )
    parser.add_argument(
        "--max-derived-nohat-ratio",
        type=float,
        default=None,
        help="Optional maximum ratio of derived class 1 (person/nohat) to class 0 (hat) in mining mode",
    )
    args = parser.parse_args(argv)

    summary = build_context_crops(
        dataset_dir=args.dataset,
        output_dir=args.output,
        limit=args.limit,
        dry_run=args.dry_run,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_counts=DEFAULT_COUNTS,
        mining_dir=args.mining_dir,
        max_derived_nohat_ratio=args.max_derived_nohat_ratio,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
