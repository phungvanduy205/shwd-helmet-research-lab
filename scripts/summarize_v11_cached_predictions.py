"""Reproducible fixed-confidence diagnosis of cached detector predictions.

Consumes cached Ultralytics predictions without running inference and evaluates
against dataset ground truth using fixed-confidence class-aware and class-agnostic
one-to-one matching.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from PIL import Image

PRODUCTION_V11_MANIFEST_SHA = "fa9bada692f2020edb6de63d2ac2a95b781eba5e063797ce1c2707b01e4c545c"
PRODUCTION_SPLIT_COUNTS = {"train": 7000, "val": 1500, "test": 1500}
SELECTION_SCOPE = "Validation diagnosis; not independent Test or web/camera performance"
INFERENCE_NOTE = "No actual inference ran. Diagnosis computed from cached predictions."
ZERO_AREA_POLICY = (
    "Permit finite zero width or zero height in cached predictions only. "
    "Retained unchanged with IoU 0. At or above user confidence, counts as FP; "
    "below threshold, not evaluated. Never matches ground truth or improves localization recall."
)


def compute_sha256(file_path: os.PathLike) -> str:
    """Compute SHA-256 hash of a file in binary mode."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU between two boxes in [x, y, w, h] format."""
    x1_min, y1_min = box1[0], box1[1]
    x1_max, y1_max = box1[0] + box1[2], box1[1] + box1[3]

    x2_min, y2_min = box2[0], box2[1]
    x2_max, y2_max = box2[0] + box2[2], box2[1] + box2[3]

    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)

    inter_w = max(0.0, inter_xmax - inter_xmin)
    inter_h = max(0.0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union_area = area1 + area2 - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def classify_size_bin(w: float, h: float) -> str:
    """Classify bounding box into tiny (<16), small ([16, 32)), or larger (>=32)."""
    dim = min(float(w), float(h))
    if dim < 16.0:
        return "tiny"
    elif dim < 32.0:
        return "small"
    else:
        return "larger"


def check_symlinks(path: Path) -> None:
    """Check that path or any of its existing ancestor components are not symlinks."""
    curr = path
    while True:
        if curr.is_symlink():
            raise ValueError(f"Symlinks are rejected: {curr}")
        if curr == curr.parent:
            break
        curr = curr.parent


def check_workspace_local(path: Path) -> None:
    """Validate that path resolves within workspace, project root, or temp dir (testing)."""
    resolved = path.resolve()
    allowed_roots = [
        Path.cwd().resolve(),
        Path(__file__).resolve().parents[1],
        Path(tempfile.gettempdir()).resolve(),
    ]
    is_local = False
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            is_local = True
            break
        except ValueError:
            continue

    if not is_local:
        raise ValueError(f"Path is not workspace-local: {resolved}")


def check_path_protection(
    output_dir: Path,
    dataset_path: Path,
    predictions_path: Path,
    summary_path: Path,
    weights_path: Optional[Path] = None,
) -> None:
    """Ensure output directory does not exist, rejects symlinks, and does not overlap inputs."""
    check_symlinks(output_dir)
    check_symlinks(dataset_path)
    check_symlinks(predictions_path)
    check_symlinks(summary_path)
    if weights_path is not None:
        check_symlinks(weights_path)

    check_workspace_local(output_dir)
    check_workspace_local(dataset_path)
    check_workspace_local(predictions_path)
    check_workspace_local(summary_path)
    if weights_path is not None:
        check_workspace_local(weights_path)

    out_resolved = output_dir.resolve()
    if out_resolved.exists():
        raise FileExistsError(f"Output directory already exists: {out_resolved}")

    inputs = [dataset_path.resolve(), predictions_path.resolve(), summary_path.resolve()]
    if weights_path is not None:
        inputs.append(weights_path.resolve())

    for inp in inputs:
        if out_resolved == inp:
            raise ValueError(f"Output path cannot be identical to input path: {inp}")
        try:
            inp.relative_to(out_resolved)
            raise ValueError(f"Output directory cannot be ancestor of input path: {inp}")
        except ValueError as e:
            if "ancestor" in str(e):
                raise
        try:
            out_resolved.relative_to(inp)
            raise ValueError(f"Output directory cannot be inside input directory: {inp}")
        except ValueError as e:
            if "inside" in str(e):
                raise


def validate_and_load_summary(summary_path: Path, dataset_path: Path) -> Tuple[dict, Path]:
    """Validate summary JSON against required schema, weights hash, split, imgsz, and dataset."""
    if not summary_path.is_file():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    with open(summary_path, "r", encoding="utf-8") as f:
        try:
            summary = json.load(f)
        except Exception as e:
            raise ValueError(f"Malformed summary JSON: {e}")

    if not isinstance(summary, dict):
        raise ValueError("Summary must be a JSON dict")

    required_keys = {
        "weights",
        "weightsSha256",
        "dataset",
        "datasetData",
        "split",
        "imgsz",
        "device",
        "metrics",
        "perClass",
        "speed",
    }
    missing_keys = required_keys - set(summary.keys())
    if missing_keys:
        raise ValueError(f"Summary missing required schema keys: {sorted(missing_keys)}")

    if summary["split"] != "val":
        raise ValueError(f"Summary split must be 'val', got: {summary['split']}")

    imgsz = summary["imgsz"]
    if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz <= 0:
        raise ValueError(f"Summary imgsz must be a positive integer, got: {imgsz}")

    weights_raw = summary["weights"]
    if not isinstance(weights_raw, str):
        raise ValueError("Summary weights path must be a string")
    weights_path = Path(weights_raw)
    if not weights_path.is_absolute():
        weights_path = (summary_path.parent / weights_path).resolve()
    else:
        weights_path = weights_path.resolve()

    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights file referenced in summary not found: {weights_path}")

    check_symlinks(weights_path)
    current_weights_sha = compute_sha256(weights_path)
    expected_weights_sha = str(summary["weightsSha256"]).lower()
    if current_weights_sha != expected_weights_sha:
        raise ValueError(
            f"Current weights SHA-256 ({current_weights_sha}) does not match summary ({expected_weights_sha})"
        )

    # Validate dataset resolution
    sum_ds_raw = summary["dataset"]
    if not isinstance(sum_ds_raw, str):
        raise ValueError("Summary dataset must be a string")

    cli_ds_resolved = dataset_path.resolve()
    sum_candidates = [
        Path(sum_ds_raw).resolve() if Path(sum_ds_raw).is_absolute() else (summary_path.parent / sum_ds_raw).resolve(),
        (Path.cwd() / sum_ds_raw).resolve(),
    ]
    dataset_matches = False
    for s_path in sum_candidates:
        if s_path == cli_ds_resolved:
            dataset_matches = True
            break
        if cli_ds_resolved.is_file() and cli_ds_resolved.parent == s_path:
            dataset_matches = True
            break
        if s_path.is_file() and s_path.parent == cli_ds_resolved:
            dataset_matches = True
            break
        if cli_ds_resolved.is_dir() and s_path.is_dir():
            try:
                if cli_ds_resolved.samefile(s_path):
                    dataset_matches = True
                    break
            except Exception:
                pass

    if not dataset_matches:
        raise ValueError(
            f"Summary dataset ({sum_ds_raw}) does not resolve to selected dataset ({cli_ds_resolved})"
        )

    return summary, weights_path


def resolve_manifest_file(dataset_path: Path) -> Path:
    """Resolve manifest file from a direct path or dataset directory."""
    if dataset_path.is_file():
        return dataset_path.resolve()
    if dataset_path.is_dir():
        for cand in ["dataset_manifest.json", "manifest.json", "v11_manifest.json"]:
            p = dataset_path / cand
            if p.is_file():
                return p.resolve()
        raise FileNotFoundError(f"No manifest JSON found in dataset directory: {dataset_path}")
    raise FileNotFoundError(f"Dataset path not found: {dataset_path}")


def load_and_validate_manifest(
    manifest_path: Path,
    enforce_sha: bool = True,
    enforce_counts: bool = True,
    expected_manifest_sha256: Optional[str] = None,
) -> Tuple[List[dict], str]:
    """Load and validate manifest rows, duplicate IDs/paths, split counts, and SHA-256."""
    check_symlinks(manifest_path)
    manifest_sha = compute_sha256(manifest_path)

    if expected_manifest_sha256 is not None:
        if (
            isinstance(expected_manifest_sha256, bool)
            or not isinstance(expected_manifest_sha256, str)
            or len(expected_manifest_sha256) != 64
            or not all(c in "0123456789abcdef" for c in expected_manifest_sha256)
        ):
            raise ValueError(
                f"expected_manifest_sha256 must be a 64-character lowercase hex string, got {expected_manifest_sha256!r}"
            )

    expected_sha = (
        expected_manifest_sha256
        if expected_manifest_sha256 is not None
        else PRODUCTION_V11_MANIFEST_SHA
    )

    if (enforce_sha or expected_manifest_sha256 is not None) and manifest_sha != expected_sha:
        raise ValueError(
            f"Manifest SHA-256 mismatch: expected {expected_sha}, got {manifest_sha}"
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        try:
            content = json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to parse manifest JSON: {e}")

    if isinstance(content, list):
        rows = content
    elif isinstance(content, dict) and "rows" in content and isinstance(content["rows"], list):
        rows = content["rows"]
    elif isinstance(content, dict) and "images" in content and isinstance(content["images"], list):
        rows = content["images"]
    else:
        raise ValueError("Manifest content must be a JSON list or dict with 'rows'/'images' list")

    seen_ids: Set[Any] = set()
    seen_images: Set[str] = set()
    counts = {"train": 0, "val": 0, "test": 0}

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {idx} is not a dict")

        for req_field in ("id", "split", "image", "label", "width", "height", "sha256", "label_sha256"):
            if req_field not in row:
                raise ValueError(f"Manifest row {idx} missing required field '{req_field}'")

        row_id = row["id"]
        if row_id in seen_ids:
            raise ValueError(f"Duplicate manifest row ID detected: {row_id}")
        seen_ids.add(row_id)

        img_ref = str(row["image"]).replace("\\", "/")
        if img_ref in seen_images:
            raise ValueError(f"Duplicate manifest image path detected: {img_ref}")
        seen_images.add(img_ref)

        split = row["split"]
        if split in counts:
            counts[split] += 1
        else:
            raise ValueError(f"Manifest row {idx} has unrecognized split: {split}")

    if enforce_counts:
        for split, expected_c in PRODUCTION_SPLIT_COUNTS.items():
            if counts[split] != expected_c:
                raise ValueError(
                    f"Manifest split count mismatch for '{split}': expected {expected_c}, got {counts[split]}"
                )

    return rows, manifest_sha


def resolve_subpath(raw_path: str, base_dirs: List[Path]) -> Path:
    """Resolve a relative or absolute subpath against a list of base directories."""
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p.resolve()
    for b in base_dirs:
        cand = (b / p).resolve()
        if cand.exists():
            return cand
    return (base_dirs[0] / p).resolve()


def load_and_validate_val_ground_truth(
    manifest_rows: List[dict],
    manifest_dir: Path,
) -> Tuple[Dict[str, dict], List[dict]]:
    """Validate all Val image+label hashes, dimensions, annotations geometry, and load ground truth."""
    val_images: Dict[str, dict] = {}
    all_annotations: List[dict] = []
    ann_id_counter = 1
    base_dirs = [manifest_dir, manifest_dir.parent, Path.cwd().resolve()]

    for row in manifest_rows:
        if row["split"] != "val":
            continue

        raw_img_path = str(row["image"])
        img_path = resolve_subpath(raw_img_path, base_dirs)
        if not img_path.is_file():
            raise FileNotFoundError(f"Val image file not found: {img_path}")
        check_symlinks(img_path)

        actual_img_sha = compute_sha256(img_path)
        expected_img_sha = str(row["sha256"]).lower()
        if actual_img_sha != expected_img_sha:
            raise ValueError(
                f"Image SHA-256 altered for {img_path}: expected {expected_img_sha}, got {actual_img_sha}"
            )

        with Image.open(img_path) as im:
            actual_w, actual_h = im.size

        expected_w = row["width"]
        expected_h = row["height"]
        if (actual_w, actual_h) != (expected_w, expected_h):
            raise ValueError(
                f"Image dimensions altered for {img_path}: expected {expected_w}x{expected_h}, got {actual_w}x{actual_h}"
            )

        raw_lbl_path = str(row["label"])
        lbl_path = resolve_subpath(raw_lbl_path, base_dirs)
        if not lbl_path.is_file():
            raise FileNotFoundError(f"Val label file not found: {lbl_path}")
        check_symlinks(lbl_path)

        actual_lbl_sha = compute_sha256(lbl_path)
        expected_lbl_sha = str(row["label_sha256"]).lower()
        if actual_lbl_sha != expected_lbl_sha:
            raise ValueError(
                f"Label SHA-256 altered for {lbl_path}: expected {expected_lbl_sha}, got {actual_lbl_sha}"
            )

        fname = os.path.basename(raw_img_path)
        if fname in val_images:
            raise ValueError(f"Duplicate Val image filename detected: {fname}")

        # Provenance source exactly declared
        prov = row.get("provenance")
        source = "unknown"
        inherited_sources: List[str] = []
        if isinstance(prov, dict):
            raw_source = prov.get("source")
            if isinstance(raw_source, str) and raw_source.strip():
                source = raw_source.strip()
            inh = prov.get("inherited_provenance")
            if isinstance(inh, dict):
                for k, v in inh.items():
                    if isinstance(v, str) and v.strip():
                        inherited_sources.append(v.strip())
                    elif isinstance(v, (list, tuple)):
                        for item in v:
                            if isinstance(item, str) and item.strip():
                                inherited_sources.append(item.strip())

        # Parse normalized YOLO label lines
        img_annotations: List[dict] = []
        with open(lbl_path, "r", encoding="utf-8") as lf:
            lines = lf.readlines()

        for line_num, line in enumerate(lines, start=1):
            line_str = line.strip()
            if not line_str:
                continue
            parts = line_str.split()
            if len(parts) != 5:
                raise ValueError(
                    f"Malformed YOLO label in {lbl_path}:{line_num}: expected 5 parts, got {len(parts)}"
                )

            cls_str, xc_str, yc_str, bw_str, bh_str = parts
            if cls_str not in ("0", "1"):
                raise ValueError(
                    f"Invalid YOLO class '{cls_str}' in {lbl_path}:{line_num}: must be strict int 0 or 1"
                )
            cls_int = int(cls_str)
            cat_id = cls_int + 1  # 0 -> 1 (hat), 1 -> 2 (person)

            try:
                xc = float(xc_str)
                yc = float(yc_str)
                bw = float(bw_str)
                bh = float(bh_str)
            except ValueError:
                raise ValueError(f"Non-numeric coordinate in {lbl_path}:{line_num}")

            if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(bw) and math.isfinite(bh)):
                raise ValueError(f"Non-finite coordinate in {lbl_path}:{line_num}")

            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                raise ValueError(f"Normalized coordinates out of bounds in {lbl_path}:{line_num}")

            # Original coordinates
            box_w = bw * float(actual_w)
            box_h = bh * float(actual_h)
            box_x = (xc - bw / 2.0) * float(actual_w)
            box_y = (yc - bh / 2.0) * float(actual_h)

            if box_w <= 0.0 or box_h <= 0.0:
                raise ValueError(f"Invalid bounding box size in {lbl_path}:{line_num}")

            if (
                box_x < -1e-3
                or box_y < -1e-3
                or box_x + box_w > actual_w + 1e-3
                or box_y + box_h > actual_h + 1e-3
            ):
                raise ValueError(f"Ground truth box extends beyond image bounds in {lbl_path}:{line_num}")

            # Clamping small numerical boundary float errors
            clamped_x = max(0.0, min(float(actual_w), box_x))
            clamped_y = max(0.0, min(float(actual_h), box_y))
            clamped_w = max(0.0, min(float(actual_w) - clamped_x, box_w))
            clamped_h = max(0.0, min(float(actual_h) - clamped_y, box_h))

            ann = {
                "id": ann_id_counter,
                "file_name": fname,
                "category_id": cat_id,
                "bbox": [clamped_x, clamped_y, clamped_w, clamped_h],
                "size_bin": classify_size_bin(clamped_w, clamped_h),
                "source": source,
            }
            ann_id_counter += 1
            img_annotations.append(ann)
            all_annotations.append(ann)

        val_images[fname] = {
            "id": row["id"],
            "file_name": fname,
            "width": actual_w,
            "height": actual_h,
            "source": source,
            "inherited_sources": sorted(list(set(inherited_sources))),
            "annotations": img_annotations,
        }

    return val_images, all_annotations


def load_and_validate_predictions(
    predictions_path: Path,
    val_images: Dict[str, dict],
) -> Tuple[List[dict], str]:
    """Strictly validate and load cached predictions without mutating original records."""
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    check_symlinks(predictions_path)
    pred_sha = compute_sha256(predictions_path)

    with open(predictions_path, "r", encoding="utf-8") as f:
        try:
            preds_raw = json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to parse predictions JSON: {e}")

    if not isinstance(preds_raw, list):
        raise ValueError("Predictions file must contain a JSON list")

    validated_preds: List[dict] = []
    for idx, p in enumerate(preds_raw):
        if not isinstance(p, dict):
            raise ValueError(f"Prediction entry {idx} is not a dict")

        if "file_name" not in p:
            raise ValueError(f"Prediction entry {idx} missing 'file_name'")

        fname = p["file_name"]
        if not isinstance(fname, str) or not fname:
            raise ValueError(f"Prediction entry {idx} invalid 'file_name'")

        if os.path.basename(fname) != fname or "/" in fname or "\\" in fname or ".." in fname:
            raise ValueError(f"Prediction entry {idx} file_name must be an exact basename: {fname}")

        if fname not in val_images:
            raise ValueError(f"Prediction entry {idx} references unknown file_name: {fname}")

        cat_id = p.get("category_id")
        if isinstance(cat_id, bool) or not isinstance(cat_id, int) or cat_id not in (1, 2):
            raise ValueError(
                f"Prediction entry {idx} has invalid category_id: {cat_id}, must be strict int 1 or 2"
            )

        score = p.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"Prediction entry {idx} has invalid score: {score}")
        score = float(score)
        if score < 0.0 or score > 1.0:
            raise ValueError(f"Prediction entry {idx} score out of bounds [0, 1]: {score}")

        bbox = p.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f"Prediction entry {idx} bbox must be list/tuple of 4 numbers, got {bbox}")

        for val in bbox:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Prediction entry {idx} bbox contains non-finite value: {bbox}")

        x, y, w, h = [float(v) for v in bbox]
        if w < 0.0 or h < 0.0:
            raise ValueError(f"Prediction entry {idx} bbox has negative width or height: {bbox}")

        validated_preds.append({
            "orig_idx": idx,
            "file_name": fname,
            "category_id": cat_id,
            "score": score,
            "bbox": [x, y, w, h],
            "image_id": p.get("image_id"),
        })

    return validated_preds, pred_sha


def evaluate_matches(
    val_images: Dict[str, dict],
    predictions: List[dict],
    conf_thresh: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Perform class-aware and class-agnostic one-to-one matching with deterministic ties."""
    filtered_preds = [p for p in predictions if p["score"] >= conf_thresh]

    # Deterministic prediction tie-breaking:
    # 1. score descending (-score)
    # 2. file_name ascending
    # 3. category_id ascending
    # 4. bbox coordinates ascending
    # 5. orig_idx ascending
    sorted_preds = sorted(
        filtered_preds,
        key=lambda p: (
            -p["score"],
            p["file_name"],
            p["category_id"],
            p["bbox"][0],
            p["bbox"][1],
            p["bbox"][2],
            p["bbox"][3],
            p["orig_idx"],
        ),
    )

    preds_by_img: Dict[str, List[dict]] = {fname: [] for fname in val_images}
    for p in sorted_preds:
        preds_by_img[p["file_name"]].append(p)

    # Annotations state tracking
    # gt_id -> {class_matched: bool, loc_matched: bool}
    gt_match_state: Dict[int, Dict[str, bool]] = {}
    pred_match_state: Dict[int, Dict[str, bool]] = {}

    for fname, img_info in val_images.items():
        gts = img_info["annotations"]
        preds = preds_by_img.get(fname, [])

        for g in gts:
            gt_match_state[g["id"]] = {"class_matched": False, "loc_matched": False}

        # 1. Class-aware matching: category-specific greedy one-to-one
        for cat_id in (1, 2):
            cat_gts = [g for g in gts if g["category_id"] == cat_id]
            cat_preds = [p for p in preds if p["category_id"] == cat_id]
            matched_cat_gt_ids: Set[int] = set()

            for p in cat_preds:
                best_gt = None
                best_iou = -1.0
                for g in cat_gts:
                    if g["id"] in matched_cat_gt_ids:
                        continue
                    iou = compute_iou(p["bbox"], g["bbox"])
                    if iou >= 0.5:
                        # Tie breaking: highest IoU, then deterministic lowest GT id
                        if iou > best_iou:
                            best_iou = iou
                            best_gt = g
                        elif iou == best_iou and best_gt is not None and g["id"] < best_gt["id"]:
                            best_gt = g

                if best_gt is not None:
                    matched_cat_gt_ids.add(best_gt["id"])
                    gt_match_state[best_gt["id"]]["class_matched"] = True
                    pred_match_state.setdefault(p["orig_idx"], {})["class_matched"] = True
                else:
                    pred_match_state.setdefault(p["orig_idx"], {})["class_matched"] = False

        # 2. Class-agnostic localization matching: separate one-to-one matching ignoring categories
        matched_loc_gt_ids: Set[int] = set()
        for p in preds:
            best_gt = None
            best_iou = -1.0
            for g in gts:
                if g["id"] in matched_loc_gt_ids:
                    continue
                iou = compute_iou(p["bbox"], g["bbox"])
                if iou >= 0.5:
                    if iou > best_iou:
                        best_iou = iou
                        best_gt = g
                    elif iou == best_iou and best_gt is not None and g["id"] < best_gt["id"]:
                        best_gt = g

            if best_gt is not None:
                matched_loc_gt_ids.add(best_gt["id"])
                gt_match_state[best_gt["id"]]["loc_matched"] = True
                pred_match_state.setdefault(p["orig_idx"], {})["loc_matched"] = True
            else:
                pred_match_state.setdefault(p["orig_idx"], {})["loc_matched"] = False

    return gt_match_state, pred_match_state


def compute_metrics_for_subset(
    images_subset: List[dict],
    filtered_preds_subset: List[dict],
    gt_match_state: Dict[int, Dict[str, bool]],
    pred_match_state: Dict[int, Dict[str, bool]],
) -> Dict[str, Any]:
    """Compute per-class, macro, localization, and size bin metrics for a subset of images."""
    cat_names = {1: "hat", 2: "person"}
    per_class: Dict[str, Any] = {}
    valid_p: List[float] = []
    valid_r: List[float] = []
    valid_f1: List[float] = []

    for cat_id, name in cat_names.items():
        cat_preds = [p for p in filtered_preds_subset if p["category_id"] == cat_id]
        cat_gts = [g for img in images_subset for g in img["annotations"] if g["category_id"] == cat_id]

        tp = sum(1 for p in cat_preds if pred_match_state.get(p["orig_idx"], {}).get("class_matched", False))
        fp = len(cat_preds) - tp
        gt_total = len(cat_gts)
        fn = gt_total - tp

        if gt_total == 0:
            precision = None
            recall = None
            f1 = None
        else:
            if (tp + fp) == 0:
                precision = None
                recall = 0.0
                f1 = None
            else:
                precision = float(tp / (tp + fp))
                recall = float(tp / gt_total)
                if (precision + recall) > 0.0:
                    f1 = float(2.0 * precision * recall / (precision + recall))
                else:
                    f1 = 0.0

        per_class[name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "gt": gt_total,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if precision is not None:
            valid_p.append(precision)
        if recall is not None:
            valid_r.append(recall)
        if f1 is not None:
            valid_f1.append(f1)

    macro_p = float(sum(valid_p) / len(valid_p)) if valid_p else None
    macro_r = float(sum(valid_r) / len(valid_r)) if valid_r else None
    macro_f1 = float(sum(valid_f1) / len(valid_f1)) if valid_f1 else None

    p_hat = per_class["hat"]["precision"]
    r_hat = per_class["hat"]["recall"]
    p_person = per_class["person"]["precision"]
    r_person = per_class["person"]["recall"]

    if p_hat is not None and r_hat is not None and p_person is not None and r_person is not None:
        min_pr = min(p_hat, r_hat, p_person, r_person)
    else:
        min_pr = None

    # Localization metrics
    all_gts = [g for img in images_subset for g in img["annotations"]]
    loc_total_gt = len(all_gts)
    loc_matched_c = sum(1 for g in all_gts if gt_match_state.get(g["id"], {}).get("loc_matched", False))
    loc_recall = float(loc_matched_c / loc_total_gt) if loc_total_gt > 0 else None

    # Size bins: min(w, h): <16 tiny, [16, 32) small, >=32 larger
    size_bins: Dict[str, Any] = {}
    for bin_name in ("tiny", "small", "larger"):
        bin_gts = [g for g in all_gts if g["size_bin"] == bin_name]
        bin_dict: Dict[str, Any] = {}

        for cat_id, name in cat_names.items():
            cat_bin_gts = [g for g in bin_gts if g["category_id"] == cat_id]
            gt_c = len(cat_bin_gts)
            c_matched = sum(1 for g in cat_bin_gts if gt_match_state.get(g["id"], {}).get("class_matched", False))
            c_rec = float(c_matched / gt_c) if gt_c > 0 else None
            bin_dict[name] = {
                "gt_count": gt_c,
                "class_matched_count": c_matched,
                "class_recall": c_rec,
            }

        bin_loc_gt_c = len(bin_gts)
        bin_loc_m_c = sum(1 for g in bin_gts if gt_match_state.get(g["id"], {}).get("loc_matched", False))
        bin_loc_rec = float(bin_loc_m_c / bin_loc_gt_c) if bin_loc_gt_c > 0 else None

        bin_dict["localization"] = {
            "gt_count": bin_loc_gt_c,
            "localization_matched_count": bin_loc_m_c,
            "localization_recall": bin_loc_rec,
        }
        size_bins[bin_name] = bin_dict

    return {
        "per_class": per_class,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "min_per_class_precision_recall": min_pr,
        "localization": {
            "gt_count": loc_total_gt,
            "matched_count": loc_matched_c,
            "recall": loc_recall,
        },
        "size_bins": size_bins,
    }


def write_summary_csv(output_csv_path: Path, full_summary: dict) -> None:
    """Write compact summary CSV covering overall, provenance sources, and size bins."""
    with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "section",
            "name",
            "gt_total",
            "hat_gt",
            "hat_tp",
            "hat_fp",
            "hat_fn",
            "hat_p",
            "hat_r",
            "hat_f1",
            "person_gt",
            "person_tp",
            "person_fp",
            "person_fn",
            "person_p",
            "person_r",
            "person_f1",
            "macro_p",
            "macro_r",
            "macro_f1",
            "min_pr",
            "loc_matched",
            "loc_recall",
        ])

        # Overall row
        m = full_summary["metrics"]
        h = m["per_class"]["hat"]
        p = m["per_class"]["person"]
        loc = full_summary["localization"]
        writer.writerow([
            "overall",
            "all",
            full_summary["totals"]["total_gt"],
            h["gt"],
            h["tp"],
            h["fp"],
            h["fn"],
            h["precision"],
            h["recall"],
            h["f1"],
            p["gt"],
            p["tp"],
            p["fp"],
            p["fn"],
            p["precision"],
            p["recall"],
            p["f1"],
            m["macro_precision"],
            m["macro_recall"],
            m["macro_f1"],
            m["min_per_class_precision_recall"],
            loc["matched_count"],
            loc["recall"],
        ])

        # Provenance rows
        for src_name, src_data in sorted(full_summary["provenance_breakdown"].items()):
            sm = src_data["metrics"]
            sh = sm["per_class"]["hat"]
            sp = sm["per_class"]["person"]
            sloc = src_data["localization"]
            writer.writerow([
                "provenance",
                src_name,
                src_data["total_gt"],
                sh["gt"],
                sh["tp"],
                sh["fp"],
                sh["fn"],
                sh["precision"],
                sh["recall"],
                sh["f1"],
                sp["gt"],
                sp["tp"],
                sp["fp"],
                sp["fn"],
                sp["precision"],
                sp["recall"],
                sp["f1"],
                sm["macro_precision"],
                sm["macro_recall"],
                sm["macro_f1"],
                sm["min_per_class_precision_recall"],
                sloc["matched_count"],
                sloc["recall"],
            ])

        # Size bin rows
        for bin_name in ("tiny", "small", "larger"):
            b = full_summary["size_bins"][bin_name]
            bh = b["hat"]
            bp = b["person"]
            bloc = b["localization"]
            writer.writerow([
                "size_bin",
                bin_name,
                bloc["gt_count"],
                bh["gt_count"],
                bh["class_matched_count"],
                "",
                "",
                "",
                bh["class_recall"],
                "",
                bp["gt_count"],
                bp["class_matched_count"],
                "",
                "",
                "",
                bp["class_recall"],
                "",
                "",
                "",
                "",
                "",
                bloc["localization_matched_count"],
                bloc["localization_recall"],
            ])


def run_diagnosis(
    dataset: str,
    predictions: str,
    summary: str,
    output: str,
    confidence: float = 0.35,
    enforce_fixed_manifest: bool = True,
    expected_manifest_sha256: Optional[str] = None,
) -> dict:
    """Execute reproducible fixed-confidence validation diagnosis and write artifacts."""
    if not (math.isfinite(confidence) and 0.0 <= confidence <= 1.0):
        raise ValueError(f"Confidence threshold out of bounds [0, 1]: {confidence}")

    dataset_path = Path(dataset).resolve()
    manifest_path = resolve_manifest_file(dataset_path)
    predictions_path = Path(predictions).resolve()
    summary_path = Path(summary).resolve()
    output_path = Path(output).resolve()

    # 1. Validate summary and weights first to obtain weights path
    summary_data, weights_path = validate_and_load_summary(summary_path, dataset_path)

    # 2. Check path protection before creating output
    check_path_protection(output_path, dataset_path, predictions_path, summary_path, weights_path)

    # 3. Load and validate manifest
    manifest_rows, manifest_sha = load_and_validate_manifest(
        manifest_path,
        enforce_sha=enforce_fixed_manifest,
        enforce_counts=enforce_fixed_manifest or (expected_manifest_sha256 is not None),
        expected_manifest_sha256=expected_manifest_sha256,
    )

    # 4. Load and validate Val ground truth (hashes, dimensions, geometry)
    val_images, all_annotations = load_and_validate_val_ground_truth(manifest_rows, manifest_path.parent)
    if not val_images:
        raise ValueError("No Val images found in manifest")

    # 5. Load and validate cached predictions
    validated_preds, predictions_sha = load_and_validate_predictions(predictions_path, val_images)

    # 6. Perform matches
    gt_match_state, pred_match_state = evaluate_matches(val_images, validated_preds, confidence)

    # 7. Compute full dataset metrics
    filtered_preds = [p for p in validated_preds if p["score"] >= confidence]
    val_images_list = list(val_images.values())
    overall_res = compute_metrics_for_subset(val_images_list, filtered_preds, gt_match_state, pred_match_state)

    # 8. Group by provenance source
    sources: Set[str] = {img["source"] for img in val_images_list}
    provenance_breakdown: Dict[str, Any] = {}

    for src in sorted(sources):
        src_images = [img for img in val_images_list if img["source"] == src]
        src_preds = [p for p in filtered_preds if val_images[p["file_name"]]["source"] == src]
        src_res = compute_metrics_for_subset(src_images, src_preds, gt_match_state, pred_match_state)

        # Collect distinct inherited sources
        src_inherited = sorted(list({s for img in src_images for s in img["inherited_sources"]}))

        provenance_breakdown[src] = {
            "image_count": len(src_images),
            "total_gt": src_res["localization"]["gt_count"],
            "predictions_count": len(src_preds),
            "inherited_sources": src_inherited,
            "metrics": {
                "per_class": src_res["per_class"],
                "macro_precision": src_res["macro_precision"],
                "macro_recall": src_res["macro_recall"],
                "macro_f1": src_res["macro_f1"],
                "min_per_class_precision_recall": src_res["min_per_class_precision_recall"],
            },
            "localization": src_res["localization"],
            "size_bins": src_res["size_bins"],
        }

    # Summary SHA-256
    summary_sha = compute_sha256(summary_path)
    weights_sha = compute_sha256(weights_path)

    raw_zero_area = sum(1 for p in validated_preds if p["bbox"][2] == 0.0 or p["bbox"][3] == 0.0)
    evaluated_zero_area = sum(1 for p in filtered_preds if p["bbox"][2] == 0.0 or p["bbox"][3] == 0.0)

    full_output = {
        "selection_scope": SELECTION_SCOPE,
        "inference_note": INFERENCE_NOTE,
        "zero_area_policy": ZERO_AREA_POLICY,
        "manifest_sha256": manifest_sha,
        "predictions_sha256": predictions_sha,
        "summary_sha256": summary_sha,
        "weights_sha256": weights_sha,
        "source_split": "val",
        "confidence_threshold": float(confidence),
        "iou_threshold": 0.5,
        "totals": {
            "total_images": len(val_images),
            "total_gt": len(all_annotations),
            "total_gt_hat": sum(1 for a in all_annotations if a["category_id"] == 1),
            "total_gt_person": sum(1 for a in all_annotations if a["category_id"] == 2),
            "total_predictions_evaluated": len(filtered_preds),
            "total_raw_predictions": len(validated_preds),
            "raw_zero_area_predictions": raw_zero_area,
            "evaluated_zero_area_predictions": evaluated_zero_area,
        },
        "metrics": {
            "per_class": overall_res["per_class"],
            "macro_precision": overall_res["macro_precision"],
            "macro_recall": overall_res["macro_recall"],
            "macro_f1": overall_res["macro_f1"],
            "min_per_class_precision_recall": overall_res["min_per_class_precision_recall"],
        },
        "localization": overall_res["localization"],
        "size_bins": overall_res["size_bins"],
        "provenance_breakdown": provenance_breakdown,
    }

    # Create output directory only after all validation and computation succeed
    output_path.mkdir(parents=True, exist_ok=False)

    out_json = output_path / "summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_output, f, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())

    out_csv = output_path / "summary.csv"
    write_summary_csv(out_csv, full_output)

    return full_output


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible fixed-confidence diagnosis of cached detector predictions."
    )
    parser.add_argument("--dataset", required=True, type=str, help="Path to manifest file or dataset root")
    parser.add_argument("--predictions", required=True, type=str, help="Path to cached predictions JSON")
    parser.add_argument("--summary", required=True, type=str, help="Path to clean-Val summary.json")
    parser.add_argument("--confidence", type=float, default=0.35, help="Confidence threshold (default: 0.35)")
    parser.add_argument("--output", required=True, type=str, help="Path to output directory")
    parser.add_argument(
        "--skip-manifest-hash-check",
        action="store_true",
        help="Skip strict production manifest hash check (for testing fixtures)",
    )
    parser.add_argument(
        "--expected-manifest-sha256",
        type=str,
        default=None,
        help="Optional 64-character lowercase hex SHA-256 of expected manifest",
    )

    args = parser.parse_args(argv)

    if args.skip_manifest_hash_check and args.expected_manifest_sha256 is not None:
        parser.error("Cannot combine --skip-manifest-hash-check with --expected-manifest-sha256")

    try:
        run_diagnosis(
            dataset=args.dataset,
            predictions=args.predictions,
            summary=args.summary,
            output=args.output,
            confidence=args.confidence,
            enforce_fixed_manifest=not args.skip_manifest_hash_check,
            expected_manifest_sha256=args.expected_manifest_sha256,
        )
    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
