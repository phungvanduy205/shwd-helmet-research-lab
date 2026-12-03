"""Run a fresh, self-managed HTTP quality snapshot on the held-out mixed cohort.

This deliberately uses the existing frozen test images and never changes model
activation, training data, or confidence settings in the application.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET = ROOT / "datasets" / "shwd_9000_v6"
RANKING = ROOT / "docs" / "reports" / "hard-crowded-mixed-test-candidates-20261102.json"
REPORT_DIR = Path(os.getenv(
    "SHWD_SNAPSHOT_REPORT_DIR",
    str(ROOT / "docs" / "reports" / "self-managed-runtime-20261108"),
))
API = os.getenv("SHWD_SNAPSHOT_API", "http://127.0.0.1:8000/api/predict")
CONFIDENCE = float(os.getenv("SHWD_SNAPSHOT_CONFIDENCE", "0.35"))


def _iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_detections_to_ground_truth(
    detections: list[dict[str, Any]], ground_truths: list[dict[str, Any]], iou_threshold: float = 0.5
) -> dict[str, Any]:
    """Torch-free greedy match used by the HTTP client snapshot."""
    matched_gt: set[int] = set()
    matches: list[dict[str, Any]] = []
    order = sorted(range(len(detections)), key=lambda i: -float(detections[i].get("confidence", 0.0)))
    for det_index in order:
        best_index, best_iou = -1, 0.0
        for gt_index, gt in enumerate(ground_truths):
            if gt_index in matched_gt:
                continue
            score = _iou(detections[det_index]["box"], gt["box"])
            if score >= iou_threshold and score > best_iou:
                best_index, best_iou = gt_index, score
        if best_index >= 0:
            matched_gt.add(best_index)
            matches.append({
                "detection_index": det_index,
                "gt_index": best_index,
                "detection_class": detections[det_index].get("classId"),
                "gt_class": ground_truths[best_index].get("classId"),
            })
    return {"matches": matches}


def _prf1(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return precision, recall, f1


def compute_metrics(detections: list[dict[str, Any]], gt_items: list[dict[str, Any]], match_res: dict[str, Any]) -> dict[str, Any]:
    gt0 = sum(g["classId"] == 0 for g in gt_items)
    gt1 = sum(g["classId"] == 1 for g in gt_items)
    pred0 = sum(d.get("classId") == 0 for d in detections)
    pred1 = sum(d.get("classId") == 1 for d in detections)
    matches = match_res["matches"]
    tp0 = sum(m["detection_class"] == 0 and m["gt_class"] == 0 for m in matches)
    tp1 = sum(m["detection_class"] == 1 and m["gt_class"] == 1 for m in matches)
    p0, r0, f10 = _prf1(tp0, pred0 - tp0, gt0 - tp0)
    p1, r1, f11 = _prf1(tp1, pred1 - tp1, gt1 - tp1)
    wrong_hardhat = sum(m["gt_class"] == 1 and m["detection_class"] == 0 for m in matches)
    matched_det = {m["detection_index"] for m in matches}
    unmatched_hardhat = sum(i not in matched_det and d.get("classId") == 0 for i, d in enumerate(detections))
    matched = len(matches)
    return {
        "gt_count": len(gt_items), "pred_count": len(detections), "loc_matched": matched,
        "loc_precision": round(matched / len(detections), 4) if detections else None,
        "loc_recall": round(matched / len(gt_items), 4) if gt_items else None,
        "p_0": p0, "r_0": r0, "f1_0": f10, "p_1": p1, "r_1": r1, "f1_1": f11,
        "gt_0": gt0, "gt_1": gt1, "pred_0": pred0, "pred_1": pred1, "tp_0": tp0, "tp_1": tp1,
        "wrong_hardhat_on_matched_nonhardhat": wrong_hardhat,
        "unmatched_hardhat": unmatched_hardhat,
        "total_false_hardhat": wrong_hardhat + unmatched_hardhat,
    }


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sums = {key: sum((row.get(key) or 0) for row in rows) for key in ("gt_count", "pred_count", "loc_matched", "gt_0", "gt_1", "pred_0", "pred_1", "tp_0", "tp_1", "wrong_hardhat_on_matched_nonhardhat", "unmatched_hardhat", "total_false_hardhat")}
    p0, r0, f10 = _prf1(sums["tp_0"], sums["pred_0"] - sums["tp_0"], sums["gt_0"] - sums["tp_0"])
    p1, r1, f11 = _prf1(sums["tp_1"], sums["pred_1"] - sums["tp_1"], sums["gt_1"] - sums["tp_1"])
    return {**sums, "loc_precision": round(sums["loc_matched"] / sums["pred_count"], 4) if sums["pred_count"] else None, "loc_recall": round(sums["loc_matched"] / sums["gt_count"], 4) if sums["gt_count"] else None, "p_0": p0, "r_0": r0, "f1_0": f10, "p_1": p1, "r_1": r1, "f1_1": f11}


def parse_ground_truth(label_file: Path, img_w: int, img_h: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for raw_line in label_file.read_text(encoding="utf-8").splitlines():
        parts = raw_line.split()
        if len(parts) != 5:
            continue
        cid, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])
        items.append({"classId": cid, "box": [max(0.0, (xc - bw / 2) * img_w), max(0.0, (yc - bh / 2) * img_h), min(float(img_w), (xc + bw / 2) * img_w), min(float(img_h), (yc + bh / 2) * img_h)]})
    return items


def run_one(model: str, item: dict) -> dict:
    image_path = DATASET / item["image"]
    label_path = DATASET / item["label"]
    raw = image_path.read_bytes()
    width, height = Image.open(image_path).size
    started = time.perf_counter()
    response = requests.post(
        API,
        params={"model": model, "confidence": CONFIDENCE, "pipeline": "robust"},
        files={"file": (image_path.name, raw, "image/jpeg")},
        timeout=900,
    )
    response.raise_for_status()
    payload = response.json()
    detections = [
        {
            "classId": int(det["classId"]),
            "label": det.get("label"),
            "confidence": float(det.get("confidence", 0.0)),
            "box": det["box"],
        }
        for det in payload.get("detections", [])
    ]
    ground_truth = parse_ground_truth(label_path, width, height)
    metrics = compute_metrics(
        detections,
        ground_truth,
        match_detections_to_ground_truth(detections, ground_truth),
    )
    return {
        "model": model,
        "id": item["id"],
        "image": item["image"],
        "gtCount": len(ground_truth),
        "gtHat": sum(g["classId"] == 0 for g in ground_truth),
        "gtNoHelmet": sum(g["classId"] == 1 for g in ground_truth),
        "status": response.status_code,
        "latencySeconds": round(time.perf_counter() - started, 3),
        "counts": payload.get("counts"),
        "metrics": metrics,
        "scanScope": payload.get("robustParameters", {}).get("scanScope"),
        "supplemental": payload.get("robustParameters", {}).get("supplementalScansEnabled"),
    }


def main() -> None:
    ranking = json.loads(RANKING.read_text(encoding="utf-8"))["ranking"][:16]
    rows: list[dict] = []
    for model in ("yolov8", "yolo11"):
        for item in ranking:
            row = run_one(model, item)
            rows.append(row)
            metrics = row["metrics"]
            print(
                model,
                item["id"],
                f"gt={row['gtCount']}",
                f"pred={metrics['pred_count']}",
                f"locR={metrics['loc_recall']}",
                f"hatR={metrics['r_0']}",
                f"noHelmetR={metrics['r_1']}",
                flush=True,
            )

    aggregate = {
        model: aggregate_metrics([r["metrics"] for r in rows if r["model"] == model])
        for model in ("yolov8", "yolo11")
    }
    report = {
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "16 difficult mixed crowded images from frozen held-out test split",
        "confidence": CONFIDENCE,
        "pipeline": "robust HTTP path used by the web UI",
        "trainingUse": False,
        "selection": ranking,
        "rows": rows,
        "aggregate": aggregate,
        "groundTruth": "Frozen YOLO labels; no tuning, training, or checkpoint selection",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Self-managed HTTP quality snapshot (2026-11-08)",
        "",
        f"- Cohort: 16 difficult crowded images from the frozen test split.",
        f"- HTTP pipeline: robust; confidence: {CONFIDENCE:.2f}; trainingUse: false.",
        "- Both YOLOv8n and YOLO11n were evaluated with identical images and protocol.",
        "",
        "| Model | GT heads | Predicted | Loc P | Loc R | Hat P | Hat R | No-helmet P | No-helmet R | False hardhats |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, metrics in aggregate.items():
        lines.append(
            f"| {model} | {metrics['gt_count']} | {metrics['pred_count']} | "
            f"{metrics['loc_precision']:.4f} | {metrics['loc_recall']:.4f} | "
            f"{metrics['p_0']} | {metrics['r_0']} | {metrics['p_1']:.4f} | "
            f"{metrics['r_1']:.4f} | {metrics['total_false_hardhat']} |"
        )
    lines += [
        "",
        "This snapshot is evidence for the current serving path only; it does not activate a new model or certify all real-world scenes.",
    ]
    (REPORT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"REPORT_WRITTEN {REPORT_DIR}")


if __name__ == "__main__":
    main()
