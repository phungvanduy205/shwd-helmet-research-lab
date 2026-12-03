"""Offline Val/Test evaluation of new nc=1 head detectors with supervised CLIP head."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import load_model, project_binary_detections, weight_path
from backend.head_cascade import classify_proposals, match_detections_to_ground_truth
from backend.head_proposals import propose_heads
from backend.helmet_verifier import load_verifier
from backend.supervised_head import load_clip_encoder, validate_head_params
from ultralytics import YOLO


@contextmanager
def hold_gpu_lease(is_gpu: bool):
    """Context manager ensuring non-overlapping GPU experiment workflow leases."""
    if not is_gpu:
        yield None
        return
    from scripts.full_workflow import acquire_gpu_workflow
    lease = acquire_gpu_workflow()
    try:
        yield lease
    finally:
        try:
            lease.close()
        except Exception:
            pass


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 hash of a local file."""
    if not path.is_file():
        return ""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sync_device(device_str: str) -> None:
    """Synchronize CUDA device if running on GPU to avoid async wall-clock mistiming."""
    if "cuda" in device_str.lower() and torch.cuda.is_available():
        torch.cuda.synchronize()


def calc_prf1(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    """Compute precision, recall, and F1. Denominator 0 returns None, never 0."""
    p = tp / (tp + fp) if (tp + fp) > 0 else None
    r = tp / (tp + fn) if (tp + fn) > 0 else None
    denom = 2 * tp + fp + fn
    f1 = 2 * tp / denom if denom else None
    return p, r, f1


def compute_metrics(
    detections: list[dict[str, Any]],
    gt_items: list[dict[str, Any]],
    match_res: dict[str, Any],
) -> dict[str, Any]:
    """Calculate localization, per-class classification, and 3x3 confusion matrix."""
    gt_count = len(gt_items)
    gt_0 = sum(1 for g in gt_items if g["classId"] == 0)
    gt_1 = sum(1 for g in gt_items if g["classId"] == 1)

    pred_count = len(detections)
    pred_0 = sum(1 for d in detections if d.get("classId") == 0)
    pred_1 = sum(1 for d in detections if d.get("classId") == 1)

    matches = match_res.get("matches", [])
    loc_matched = len(matches)
    loc_precision = round(loc_matched / pred_count, 4) if pred_count > 0 else None
    loc_recall = round(loc_matched / gt_count, 4) if gt_count > 0 else None

    tp_0 = sum(1 for m in matches if m["detection_class"] == 0 and m["gt_class"] == 0)
    tp_1 = sum(1 for m in matches if m["detection_class"] == 1 and m["gt_class"] == 1)
    fp_0 = pred_0 - tp_0
    fp_1 = pred_1 - tp_1
    fn_0 = gt_0 - tp_0
    fn_1 = gt_1 - tp_1

    p_0, r_0, f1_0 = calc_prf1(tp_0, fp_0, fn_0)
    p_1, r_1, f1_1 = calc_prf1(tp_1, fp_1, fn_1)

    m_0_0 = tp_0
    m_0_1 = sum(1 for m in matches if m["gt_class"] == 0 and m["detection_class"] == 1)
    m_1_0 = sum(1 for m in matches if m["gt_class"] == 1 and m["detection_class"] == 0)
    m_1_1 = tp_1

    matched_gt = {m["gt_index"] for m in matches}
    unmatched_gt_0 = sum(1 for idx, g in enumerate(gt_items) if idx not in matched_gt and g["classId"] == 0)
    unmatched_gt_1 = sum(1 for idx, g in enumerate(gt_items) if idx not in matched_gt and g["classId"] == 1)

    matched_det = {m["detection_index"] for m in matches}
    unmatched_pred_0 = sum(1 for idx, d in enumerate(detections) if idx not in matched_det and d.get("classId") == 0)
    unmatched_pred_1 = sum(1 for idx, d in enumerate(detections) if idx not in matched_det and d.get("classId") == 1)

    wrong_hardhat = m_1_0
    wrong_rate = round(wrong_hardhat / gt_1, 4) if gt_1 > 0 else None

    return {
        "gt_count": gt_count,
        "gt_0": gt_0,
        "gt_1": gt_1,
        "pred_count": pred_count,
        "pred_0": pred_0,
        "pred_1": pred_1,
        "loc_matched": loc_matched,
        "loc_precision": loc_precision,
        "loc_recall": loc_recall,
        "tp_0": tp_0,
        "fp_0": fp_0,
        "fn_0": fn_0,
        "p_0": p_0,
        "r_0": r_0,
        "f1_0": f1_0,
        "tp_1": tp_1,
        "fp_1": fp_1,
        "fn_1": fn_1,
        "p_1": p_1,
        "r_1": r_1,
        "f1_1": f1_1,
        "confusion_matrix": {
            "gt_0": {"pred_0": m_0_0, "pred_1": m_0_1, "background": unmatched_gt_0},
            "gt_1": {"pred_0": m_1_0, "pred_1": m_1_1, "background": unmatched_gt_1},
            "background": {"pred_0": unmatched_pred_0, "pred_1": unmatched_pred_1, "background": 0},
        },
        "wrong_hardhat_on_matched_nonhardhat": wrong_hardhat,
        "wrong_hardhat_per_negative_head": wrong_rate,
        "unmatched_hardhat": unmatched_pred_0,
        "total_false_hardhat": wrong_hardhat + unmatched_pred_0,
    }


def aggregate_metrics(metrics_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics across multiple images into totals and rate metrics."""
    gt_count = sum(m["gt_count"] for m in metrics_list)
    gt_0 = sum(m["gt_0"] for m in metrics_list)
    gt_1 = sum(m["gt_1"] for m in metrics_list)
    pred_count = sum(m["pred_count"] for m in metrics_list)
    pred_0 = sum(m["pred_0"] for m in metrics_list)
    pred_1 = sum(m["pred_1"] for m in metrics_list)
    loc_matched = sum(m["loc_matched"] for m in metrics_list)

    loc_precision = round(loc_matched / pred_count, 4) if pred_count > 0 else None
    loc_recall = round(loc_matched / gt_count, 4) if gt_count > 0 else None

    tp_0 = sum(m["tp_0"] for m in metrics_list)
    fp_0 = pred_0 - tp_0
    fn_0 = gt_0 - tp_0

    tp_1 = sum(m["tp_1"] for m in metrics_list)
    fp_1 = pred_1 - tp_1
    fn_1 = gt_1 - tp_1

    p_0, r_0, f1_0 = calc_prf1(tp_0, fp_0, fn_0)
    p_1, r_1, f1_1 = calc_prf1(tp_1, fp_1, fn_1)

    cm = {
        "gt_0": {
            "pred_0": sum(m["confusion_matrix"]["gt_0"]["pred_0"] for m in metrics_list),
            "pred_1": sum(m["confusion_matrix"]["gt_0"]["pred_1"] for m in metrics_list),
            "background": sum(m["confusion_matrix"]["gt_0"]["background"] for m in metrics_list),
        },
        "gt_1": {
            "pred_0": sum(m["confusion_matrix"]["gt_1"]["pred_0"] for m in metrics_list),
            "pred_1": sum(m["confusion_matrix"]["gt_1"]["pred_1"] for m in metrics_list),
            "background": sum(m["confusion_matrix"]["gt_1"]["background"] for m in metrics_list),
        },
        "background": {
            "pred_0": sum(m["confusion_matrix"]["background"]["pred_0"] for m in metrics_list),
            "pred_1": sum(m["confusion_matrix"]["background"]["pred_1"] for m in metrics_list),
            "background": 0,
        },
    }

    wrong_hardhat = cm["gt_1"]["pred_0"]
    wrong_rate = round(wrong_hardhat / gt_1, 4) if gt_1 > 0 else None
    unmatched_hardhat = cm["background"]["pred_0"]

    return {
        "gt_count": gt_count,
        "gt_0": gt_0,
        "gt_1": gt_1,
        "pred_count": pred_count,
        "pred_0": pred_0,
        "pred_1": pred_1,
        "loc_matched": loc_matched,
        "loc_precision": loc_precision,
        "loc_recall": loc_recall,
        "tp_0": tp_0,
        "fp_0": fp_0,
        "fn_0": fn_0,
        "p_0": p_0,
        "r_0": r_0,
        "f1_0": f1_0,
        "tp_1": tp_1,
        "fp_1": fp_1,
        "fn_1": fn_1,
        "p_1": p_1,
        "r_1": r_1,
        "f1_1": f1_1,
        "confusion_matrix": cm,
        "wrong_hardhat_on_matched_nonhardhat": wrong_hardhat,
        "wrong_hardhat_per_negative_head": wrong_rate,
        "unmatched_hardhat": unmatched_hardhat,
        "total_false_hardhat": wrong_hardhat + unmatched_hardhat,
    }


def serialize_det(d: dict[str, Any]) -> dict[str, Any]:
    """Serialize detection bounding box and separate localization confidence vs probability."""
    item: dict[str, Any] = {
        "box": [round(float(x), 2) for x in d.get("box", [])],
        "classId": d.get("classId"),
        "label": d.get("label"),
        "confidence": round(float(d.get("confidence", 0.0)), 4),
    }
    if "rawConfidence" in d:
        item["rawConfidence"] = round(float(d["rawConfidence"]), 4)
    if "classProbability" in d:
        item["classProbability"] = round(float(d["classProbability"]), 4)
    return item


def parse_ground_truth(label_file: Path, img_w: int, img_h: int) -> list[dict[str, Any]]:
    """Parse normalized 5-field YOLO ground truth boxes and convert to pixel coordinates."""
    items: list[dict[str, Any]] = []
    lines = label_file.read_text(encoding="utf-8").splitlines()
    for line_idx, raw_line in enumerate(lines, 1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Malformed label in {label_file}:{line_idx}; expected 5 fields")
        try:
            cid = int(parts[0])
            xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError as exc:
            raise ValueError(f"Non-numeric label data in {label_file}:{line_idx}: {exc}") from exc
        if cid not in (0, 1):
            raise ValueError(f"Invalid class {cid} in {label_file}:{line_idx}; expected 0 or 1")
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            raise ValueError(f"Out of bounds coordinates in {label_file}:{line_idx}")

        x1 = max(0.0, (xc - bw / 2.0) * img_w)
        y1 = max(0.0, (yc - bh / 2.0) * img_h)
        x2 = min(float(img_w), (xc + bw / 2.0) * img_w)
        y2 = min(float(img_h), (yc + bh / 2.0) * img_h)
        if x2 <= x1 or y2 <= y1:
            continue
        items.append({
            "classId": cid,
            "label": "hat" if cid == 0 else "person",
            "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
        })
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate nc=1 head detectors with supervised CLIP head.")
    parser.add_argument("--head", required=True, help="Path to supervised logistic head parameters JSON")
    parser.add_argument("--output", required=True, help="Path to output directory (must not exist)")
    parser.add_argument("--dataset", default="datasets/shwd_9000_v6", help="Dataset directory path")
    parser.add_argument("--split", choices=["val", "test"], default="val", help="Dataset split to evaluate")
    parser.add_argument("--limit", type=int, default=32, help="Number of cohort images (0 for all)")
    parser.add_argument("--weights-v8", default=None, help="Path to new nc=1 YOLOv8 checkpoint")
    parser.add_argument("--weights-v11", default=None, help="Path to new nc=1 YOLO11 checkpoint")
    parser.add_argument("--device", default="cpu", help="Device (cpu or CUDA index)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input resolution (default 640)")
    parser.add_argument("--tiles", action="store_true", default=False, help="Enable multi-region head proposals")
    parser.add_argument("--confidence", type=float, default=0.35, help="Detection confidence threshold")
    args = parser.parse_args()

    torch.set_num_threads(4)
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    if not (0.0 < args.confidence < 1.0):
        parser.error("--confidence must be strictly between 0 and 1")
    if args.imgsz <= 0:
        parser.error("--imgsz must be > 0")
    if not args.weights_v8 and not args.weights_v11:
        parser.error("At least one of --weights-v8 or --weights-v11 must be provided")

    device_str = args.device.strip()
    if device_str.isdecimal():
        device_str = f"cuda:{device_str}"
    is_gpu = (device_str.lower() != "cpu") and bool(device_str)

    # Validate paths: output cannot exist, cannot be ancestor of dataset/source/head/weights
    out_dir = Path(args.output).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    dataset_dir = (ROOT / args.dataset).resolve() if not Path(args.dataset).is_absolute() else Path(args.dataset).resolve()
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset directory not found: {dataset_dir}")
    if out_dir.is_relative_to(dataset_dir):
        raise ValueError(f"Output directory cannot be inside dataset directory: {out_dir}")
    if dataset_dir.is_relative_to(out_dir):
        raise ValueError(f"Output directory cannot be ancestor of dataset directory: {out_dir}")
    if ROOT.resolve().is_relative_to(out_dir):
        raise ValueError(f"Output directory cannot be ancestor of Project ROOT: {out_dir}")

    head_file = Path(args.head).resolve()
    if not head_file.is_file():
        raise FileNotFoundError(f"Head parameters file not found: {head_file}")
    if head_file.is_relative_to(out_dir):
        raise ValueError(f"Output directory cannot contain head parameters file: {out_dir}")

    models_to_test: dict[str, Path] = {}
    if args.weights_v8:
        wp_v8 = Path(args.weights_v8).resolve()
        if not wp_v8.is_file():
            raise FileNotFoundError(f"Weights file for YOLOv8 not found: {wp_v8}")
        if wp_v8.is_relative_to(out_dir):
            raise ValueError(f"Output directory cannot contain YOLOv8 weights: {out_dir}")
        models_to_test["yolov8"] = wp_v8
    if args.weights_v11:
        wp_v11 = Path(args.weights_v11).resolve()
        if not wp_v11.is_file():
            raise FileNotFoundError(f"Weights file for YOLO11 not found: {wp_v11}")
        if wp_v11.is_relative_to(out_dir):
            raise ValueError(f"Output directory cannot contain YOLO11 weights: {out_dir}")
        models_to_test["yolo11"] = wp_v11

    with hold_gpu_lease(is_gpu):
        # 1. Load and validate supervised head JSON and CLIP encoder
        head_raw = json.loads(head_file.read_text(encoding="utf-8"))
        head_params = validate_head_params(head_raw)
        clip_encoder, clip_preprocess, actual_clip_sha, _ = load_clip_encoder(ROOT, device=device_str)
        if actual_clip_sha.lower() != head_params["encoder_sha256"].lower():
            raise ValueError(
                f"Encoder SHA mismatch: actual {actual_clip_sha} != head {head_params['encoder_sha256']}"
            )

        # 2. Validate dataset manifest and split_manifest.csv
        manifest_path = dataset_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Dataset manifest missing: {manifest_path}")
        dataset_manifest_sha = file_sha256(manifest_path)
        expected_dm = head_params.get("dataset_manifest_sha256")
        if not expected_dm or dataset_manifest_sha.lower() != expected_dm.lower():
            raise ValueError(f"Dataset manifest SHA mismatch: {dataset_manifest_sha} != {expected_dm}")

        csv_path = dataset_dir / "reports" / "split_manifest.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"split_manifest.csv missing: {csv_path}")
        source_csv_sha = file_sha256(csv_path)
        expected_csv = head_params.get("source_csv_sha256") or head_params.get("source_manifest_sha256")
        if not expected_csv or source_csv_sha.lower() != expected_csv.lower():
            raise ValueError(f"split_manifest.csv SHA mismatch: {source_csv_sha} != {expected_csv}")

        with csv_path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            manifest_rows = list(reader)

        req_cols = {"id", "split", "output_image", "output_label"}
        if not req_cols.issubset(reader.fieldnames or []):
            raise ValueError(f"split_manifest.csv missing required columns: {req_cols - set(reader.fieldnames or [])}")

        split_counts = {"train": 0, "val": 0, "test": 0}
        seen_ids: set[str] = set()
        seen_imgs: set[str] = set()
        seen_lbls: set[str] = set()

        for r in manifest_rows:
            rid = r["id"]
            if rid in seen_ids:
                raise ValueError(f"Duplicate id in manifest: {rid}")
            seen_ids.add(rid)

            sp = r["split"]
            if sp not in split_counts:
                raise ValueError(f"Invalid split '{sp}' in row {rid}")
            split_counts[sp] += 1

            img_rel = r["output_image"]
            lbl_rel = r["output_label"]
            if img_rel in seen_imgs or lbl_rel in seen_lbls:
                raise ValueError(f"Duplicate image or label path in manifest: {img_rel}")
            seen_imgs.add(img_rel)
            seen_lbls.add(lbl_rel)

            img_p = (dataset_dir / img_rel).resolve()
            lbl_p = (dataset_dir / lbl_rel).resolve()
            if not img_p.is_relative_to(dataset_dir) or not lbl_p.is_relative_to(dataset_dir):
                raise ValueError(f"Path in row {rid} traverses outside dataset")

            norm_img = img_rel.replace("\\", "/")
            norm_lbl = lbl_rel.replace("\\", "/")
            if not norm_img.startswith(f"images/{sp}/"):
                raise ValueError(f"Image {norm_img} not in images/{sp}/")
            if not norm_lbl.startswith(f"labels/{sp}/"):
                raise ValueError(f"Label {norm_lbl} not in labels/{sp}/")

        if split_counts["train"] != 6300 or split_counts["val"] != 1350 or split_counts["test"] != 1350:
            raise ValueError(f"Split counts mismatch: expected 6300/1350/1350, got {split_counts}")

        # 3. Deterministic fixed random seed 42 shuffling and cohort selection (no prediction-based stratification)
        split_rows = [r for r in manifest_rows if r["split"] == args.split]
        random.Random(42).shuffle(split_rows)
        selected_rows = split_rows[:args.limit] if args.limit > 0 else split_rows

        # 4. Record hashes before evaluation to guarantee weights and head stability
        initial_shas: dict[str, str] = {
            "head": file_sha256(head_file),
            "dataset_manifest": dataset_manifest_sha,
            "split_manifest_csv": source_csv_sha,
            "verifier_config": file_sha256(ROOT / "backend/verifier/config.json"),
        }
        baseline_shas: dict[str, str] = {}
        for key, wp in models_to_test.items():
            initial_shas[f"{key}_nc1"] = file_sha256(wp)
            b_wp = weight_path(key)
            if b_wp.is_file():
                b_sha = file_sha256(b_wp)
                initial_shas[f"{key}_baseline"] = b_sha
                baseline_shas[key] = b_sha

        # 5. Load baseline and nc=1 models; verify nc=1 on new checkpoints
        nc1_models: dict[str, Any] = {}
        base_models: dict[str, Any] = {}
        for key, wp in models_to_test.items():
            m_nc1 = YOLO(str(wp), task="detect")
            if len(m_nc1.names) != 1:
                raise ValueError(f"Expected nc=1 for new checkpoint {wp}, got {len(m_nc1.names)}: {m_nc1.names}")
            nc1_models[key] = m_nc1
            base_models[key] = load_model(key)
            if len(base_models[key].names) != 2:
                raise ValueError(f"Expected nc=2 for serving baseline {key}, got {len(base_models[key].names)}")

        # Single-pass baseline verifier loaded once
        verifier = load_verifier(ROOT)
        if verifier is None:
            raise RuntimeError("Serving verifier unavailable; refusing a different baseline")

        # 6. Run evaluation per model
        results_by_model: dict[str, Any] = {}
        for key in models_to_test:
            base_model = base_models[key]
            nc1_model = nc1_models[key]

            base_img_metrics: list[dict[str, Any]] = []
            cascade_img_metrics: list[dict[str, Any]] = []
            base_latencies: list[float] = []
            cascade_latencies: list[float] = []
            images_report: list[dict[str, Any]] = []

            for row in selected_rows:
                img_path = dataset_dir / row["output_image"]
                lbl_path = dataset_dir / row["output_label"]
                with Image.open(img_path) as orig:
                    picture = orig.convert("RGB")
                img_w, img_h = picture.width, picture.height
                gt_boxes = parse_ground_truth(lbl_path, img_w, img_h)

                # Baseline single-pass serving evaluation
                sync_device(device_str)
                t_b0 = time.perf_counter()
                b_res = base_model.predict(
                    picture, conf=args.confidence, imgsz=640, rect=False, iou=0.7,
                    max_det=300, device=device_str, verbose=False
                )[0]
                sync_device(device_str)
                t_b_det = time.perf_counter()

                raw_dets = []
                if b_res.boxes is not None and len(b_res.boxes) > 0:
                    for b, c, s in zip(b_res.boxes.xyxy.cpu().tolist(), b_res.boxes.cls.cpu().tolist(), b_res.boxes.conf.cpu().tolist()):
                        cid = int(c)
                        raw_dets.append({
                            "classId": cid, "rawClassId": cid, "label": "hat" if cid == 0 else "person",
                            "confidence": float(s), "rawConfidence": float(s), "box": [float(x) for x in b],
                        })
                v_dets = verifier.verify(picture, raw_dets)
                base_dets = project_binary_detections(v_dets, img_w, img_h)
                sync_device(device_str)
                t_b_end = time.perf_counter()

                b_wall_ms = round((t_b_end - t_b0) * 1000.0, 2)
                base_latencies.append(b_wall_ms)
                base_match = match_detections_to_ground_truth(base_dets, gt_boxes, iou_threshold=0.5)
                b_metrics = compute_metrics(base_dets, gt_boxes, base_match)
                base_img_metrics.append(b_metrics)

                # New nc=1 model evaluation
                sync_device(device_str)
                t_c0 = time.perf_counter()
                if args.tiles:
                    prop_out = propose_heads(
                        nc1_model, picture, imgsz=args.imgsz, conf=0.05,
                        min_score=args.confidence, device=device_str
                    )
                    proposals = prop_out["detections"]
                else:
                    c_res = nc1_model.predict(
                        picture, conf=args.confidence, imgsz=args.imgsz, rect=False, iou=0.7,
                        max_det=300, device=device_str, verbose=False
                    )[0]
                    proposals = []
                    if c_res.boxes is not None and len(c_res.boxes) > 0:
                        for b, c, s in zip(c_res.boxes.xyxy.cpu().tolist(), c_res.boxes.cls.cpu().tolist(), c_res.boxes.conf.cpu().tolist()):
                            bx = [float(x) for x in b]
                            if bx[2] <= bx[0] or bx[3] <= bx[1]:
                                continue
                            proposals.append({
                                "classId": 0, "rawClassId": int(c), "label": "head",
                                "confidence": float(s), "rawConfidence": float(s), "box": bx,
                            })
                sync_device(device_str)
                t_c_det = time.perf_counter()

                cascade_dets = classify_proposals(
                    picture, proposals, clip_encoder, clip_preprocess, head_params, device=device_str
                )
                sync_device(device_str)
                t_c_end = time.perf_counter()

                c_wall_ms = round((t_c_end - t_c0) * 1000.0, 2)
                cascade_latencies.append(c_wall_ms)
                cascade_match = match_detections_to_ground_truth(cascade_dets, gt_boxes, iou_threshold=0.5)
                c_metrics = compute_metrics(cascade_dets, gt_boxes, cascade_match)
                cascade_img_metrics.append(c_metrics)

                images_report.append({
                    "id": row["id"],
                    "gt": {
                        "boxes": gt_boxes,
                        "count": len(gt_boxes),
                        "class_0": sum(1 for g in gt_boxes if g["classId"] == 0),
                        "class_1": sum(1 for g in gt_boxes if g["classId"] == 1),
                    },
                    "baseline": {
                        "latency_ms": b_wall_ms,
                        "det_latency_ms": round((t_b_det - t_b0) * 1000.0, 2),
                        "metrics": b_metrics,
                        "detections": [serialize_det(d) for d in base_dets],
                    },
                    "new_nc1_cascade": {
                        "latency_ms": c_wall_ms,
                        "det_latency_ms": round((t_c_det - t_c0) * 1000.0, 2),
                        "cls_latency_ms": round((t_c_end - t_c_det) * 1000.0, 2),
                        "metrics": c_metrics,
                        "detections": [serialize_det(d) for d in cascade_dets],
                    },
                })

            # Aggregate totals across images
            base_totals = aggregate_metrics(base_img_metrics)
            cascade_totals = aggregate_metrics(cascade_img_metrics)

            b_total_ms = round(sum(base_latencies), 2)
            c_total_ms = round(sum(cascade_latencies), 2)
            num_imgs = len(selected_rows)

            results_by_model[key] = {
                "nc1_checkpoint": str(models_to_test[key]),
                "nc1_checkpoint_sha256": initial_shas[f"{key}_nc1"],
                "baseline_checkpoint": str(weight_path(key)),
                "baseline_checkpoint_sha256": baseline_shas.get(key, ""),
                "baseline": {
                    "totals": base_totals,
                    "timing": {
                        "total_wall_ms": b_total_ms,
                        "mean_per_image_ms": round(b_total_ms / num_imgs, 2) if num_imgs else 0.0,
                        "static_throughput_fps": round(num_imgs / (b_total_ms / 1000.0), 2) if b_total_ms > 0 else 0.0,
                    },
                },
                "new_nc1_cascade": {
                    "totals": cascade_totals,
                    "timing": {
                        "total_wall_ms": c_total_ms,
                        "mean_per_image_ms": round(c_total_ms / num_imgs, 2) if num_imgs else 0.0,
                        "static_throughput_fps": round(num_imgs / (c_total_ms / 1000.0), 2) if c_total_ms > 0 else 0.0,
                    },
                },
                "images": images_report,
            }

        # 7. Re-check file SHAs to ensure no file was overwritten or modified during evaluation
        if file_sha256(head_file) != initial_shas["head"]:
            raise RuntimeError(f"Head file changed during evaluation: {head_file}")
        for source, key in ((manifest_path, "dataset_manifest"), (csv_path, "split_manifest_csv"),
                            (ROOT / "backend/verifier/config.json", "verifier_config")):
            if file_sha256(source) != initial_shas[key]:
                raise RuntimeError(f"Evaluation source changed: {source}")
        for key, wp in models_to_test.items():
            if file_sha256(wp) != initial_shas[f"{key}_nc1"]:
                raise RuntimeError(f"nc=1 weights for {key} changed during evaluation: {wp}")
            b_wp = weight_path(key)
            if file_sha256(b_wp) != initial_shas.get(f"{key}_baseline"):
                raise RuntimeError(f"Baseline weights for {key} changed during evaluation: {b_wp}")

        # 8. Assemble summary and write output files
        summary = {
            "version": 1,
            "evaluation_type": "nc1_head_detectors_paired_eval",
            "dataset": {
                "path": str(dataset_dir),
                "split": args.split,
                "dataset_manifest_sha256": dataset_manifest_sha,
                "split_manifest_csv_sha256": source_csv_sha,
                "cohort_size": len(selected_rows),
                "image_ids": [r["id"] for r in selected_rows],
            },
            "head_params": {
                "file": str(head_file),
                "sha256": initial_shas["head"],
                "threshold": head_params["threshold"],
                "crop_expansion": head_params["crop_expansion"],
                "encoder_sha256": head_params["encoder_sha256"],
            },
            "parameters": {
                "confidence": args.confidence,
                "imgsz": args.imgsz,
                "tiles": args.tiles,
                "device": device_str,
                "limit": args.limit,
            },
            "metrics_flags": {
                "mAP": None,
                "mAP_flag": "not_measured",
                "AP_S": None,
                "AP_S_flag": "not_measured",
                "physical_camera_fps": None,
                "physical_camera_fps_flag": "not_measured",
            },
            "hardware_note": "Offline benchmark on static images; static throughput does not measure physical live-camera FPS.",
            "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                         "torchVersion": str(torch.__version__), "torchThreads": torch.get_num_threads(),
                         "baselineVerifierDevice": "cpu", "cascadeEncoderDevice": device_str,
                         "speedComparable": device_str == "cpu"},
            "diagnostic_note": (
                "Baseline weights have seen some SHWD v6 training images; comparison is paired diagnostic, "
                "not fresh independent benchmark. Supervised head threshold is fixed from source head."
            ),
            "models": results_by_model,
        }

        out_dir.mkdir(parents=True, exist_ok=False)
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        # Flat CSV per model/phase/class
        csv_headers = [
            "model", "phase", "class", "tp", "fp", "fn", "precision", "recall", "f1",
            "gt_count", "pred_count", "loc_matched", "loc_precision", "loc_recall",
            "wrong_hardhat_per_neg_head", "unmatched_hardhat", "total_wall_ms",
            "mean_per_image_ms", "static_throughput_fps",
        ]
        csv_rows: list[list[Any]] = []
        for mod_key, mod_data in results_by_model.items():
            for phase_key in ("baseline", "new_nc1_cascade"):
                phase_totals = mod_data[phase_key]["totals"]
                phase_timing = mod_data[phase_key]["timing"]
                # Class 0: hardhat
                csv_rows.append([
                    mod_key, phase_key, "0_hardhat",
                    phase_totals["tp_0"], phase_totals["fp_0"], phase_totals["fn_0"],
                    phase_totals["p_0"], phase_totals["r_0"], phase_totals["f1_0"],
                    phase_totals["gt_0"], phase_totals["pred_0"], phase_totals["loc_matched"],
                    phase_totals["loc_precision"], phase_totals["loc_recall"],
                    phase_totals["wrong_hardhat_per_negative_head"], phase_totals["unmatched_hardhat"],
                    phase_timing["total_wall_ms"], phase_timing["mean_per_image_ms"],
                    phase_timing["static_throughput_fps"],
                ])
                # Class 1: nonhardhat
                csv_rows.append([
                    mod_key, phase_key, "1_nonhardhat",
                    phase_totals["tp_1"], phase_totals["fp_1"], phase_totals["fn_1"],
                    phase_totals["p_1"], phase_totals["r_1"], phase_totals["f1_1"],
                    phase_totals["gt_1"], phase_totals["pred_1"], phase_totals["loc_matched"],
                    phase_totals["loc_precision"], phase_totals["loc_recall"],
                    phase_totals["wrong_hardhat_per_negative_head"], phase_totals["unmatched_hardhat"],
                    phase_timing["total_wall_ms"], phase_timing["mean_per_image_ms"],
                    phase_timing["static_throughput_fps"],
                ])

        metrics_csv_path = out_dir / "metrics.csv"
        with metrics_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(csv_headers)
            writer.writerows(csv_rows)

        print(f"Evaluation completed successfully.")
        print(f"Summary JSON: {summary_path}")
        print(f"Metrics CSV:  {metrics_csv_path}")


if __name__ == "__main__":
    main()
