"""Evaluate the currently registered HTTP serving pipeline on a held-out cohort."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_head_detectors import aggregate_metrics, compute_metrics, match_detections_to_ground_truth, parse_ground_truth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ranking", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("yolov8", "yolo11"), required=True)
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--api", default="http://127.0.0.1:8000/api/predict")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    dataset = args.dataset.resolve()
    ranking = json.loads(args.ranking.read_text(encoding="utf-8"))["ranking"][: args.limit]
    rows = []
    for item in ranking:
        image_path = dataset / item["image"]
        label_path = dataset / item["label"]
        raw = image_path.read_bytes()
        with Image.open(image_path) as image:
            width, height = image.size
        started = time.perf_counter()
        response = requests.post(
            args.api,
            params={"model": args.model, "confidence": args.confidence, "pipeline": "robust"},
            files={"file": (image_path.name, raw, "image/jpeg")},
            timeout=900,
        )
        response.raise_for_status()
        payload = response.json()
        detections = [
            {"classId": int(det["classId"]), "confidence": float(det.get("confidence", 0.0)), "box": det["box"]}
            for det in payload.get("detections", [])
        ]
        gt = parse_ground_truth(label_path, width, height)
        metrics = compute_metrics(detections, gt, match_detections_to_ground_truth(detections, gt))
        rows.append({
            "id": item["id"],
            "image": item["image"],
            "counts": payload.get("counts"),
            "metrics": metrics,
            "latencyMs": round((time.perf_counter() - started) * 1000.0, 2),
            "scanScope": payload.get("robustParameters", {}).get("scanScope"),
        })
        print(item["id"], metrics["loc_recall"], metrics["r_0"], metrics["r_1"], flush=True)

    report = {
        "model": args.model,
        "dataset": str(dataset),
        "scope": "held-out current v4 crowded tiny-head cohort through HTTP robust pipeline",
        "trainingUse": False,
        "confidence": args.confidence,
        "rows": rows,
        "aggregate": aggregate_metrics([row["metrics"] for row in rows]),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
