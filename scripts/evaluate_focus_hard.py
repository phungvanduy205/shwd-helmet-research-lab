"""Run a completed checkpoint on held-out crowded and tiny-head images."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_head_detectors import aggregate_metrics, compute_metrics, match_detections_to_ground_truth, parse_ground_truth
from backend.head_proposals import map_box_to_original, plan_regions


def iou(left: list[float], right: list[float]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 0:
        return 0.0
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return area / max(1e-9, left_area + right_area - area)


def tile_predict(model, picture, imgsz: int, confidence: float, device: str, tiles: bool, merge_iou: float) -> list[dict]:
    regions = plan_regions(picture, min_dimension=320, overlap=0.20) if tiles else [(0, 0, picture.width, picture.height)]
    candidates = []
    for region in regions:
        x1, y1, x2, y2 = region
        tile = picture.crop((x1, y1, x2, y2))
        result = model.predict(tile, imgsz=imgsz, conf=confidence, iou=0.7, max_det=300, device=device, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            continue
        for box, cls, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
            mapped = map_box_to_original(box, region, picture.width, picture.height)
            if mapped is not None:
                candidates.append({"classId": int(cls), "confidence": float(score), "box": mapped})
    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    kept = []
    for candidate in candidates:
        if any(candidate["classId"] == existing["classId"] and iou(candidate["box"], existing["box"]) >= merge_iou for existing in kept):
            continue
        kept.append(candidate)
        if len(kept) >= 300:
            break
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ranking", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--device", default="0")
    parser.add_argument("--tiles", action="store_true")
    parser.add_argument("--merge-iou", type=float, default=0.30)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)
    dataset = args.dataset.resolve()
    ranking = json.loads(args.ranking.read_text(encoding="utf-8"))["ranking"][: args.limit]
    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()), task="detect")
    rows = []
    for item in ranking:
        image_path = dataset / item["image"]
        label_path = dataset / item["label"]
        with Image.open(image_path) as image:
            picture = image.convert("RGB")
        gt = parse_ground_truth(label_path, picture.width, picture.height)
        started = time.perf_counter()
        detections = tile_predict(model, picture, args.imgsz, args.confidence, args.device, args.tiles, args.merge_iou)
        metrics = compute_metrics(detections, gt, match_detections_to_ground_truth(detections, gt))
        rows.append({
            "id": item["id"],
            "image": item["image"],
            "gtCount": len(gt),
            "metrics": metrics,
            "latencyMs": round((time.perf_counter() - started) * 1000.0, 2),
        })
        print(item["id"], metrics["loc_recall"], metrics["r_0"], metrics["r_1"], flush=True)

    report = {
        "weights": str(args.weights.resolve()),
        "dataset": str(dataset),
        "scope": "held-out crowded tiny-head cohort",
        "trainingUse": False,
        "imgsz": args.imgsz,
        "confidence": args.confidence,
        "tiles": args.tiles,
        "mergeIoU": args.merge_iou,
        "rows": rows,
        "aggregate": aggregate_metrics([row["metrics"] for row in rows]),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
