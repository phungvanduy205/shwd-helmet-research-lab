"""Evaluate a completed focus checkpoint on a declared dataset split."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=960)
    args = parser.parse_args()
    max_det = 400

    weights = args.weights.resolve()
    data = args.data.resolve()
    output = args.output.resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if not data.is_file():
        raise FileNotFoundError(data)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    from ultralytics import YOLO

    model = YOLO(str(weights), task="detect")
    metrics = model.val(
        data=str(data),
        split=args.split,
        imgsz=args.imgsz,
        batch=1,
        device=args.device,
        workers=0,
        conf=0.001,
        iou=0.7,
        max_det=max_det,
        rect=False,
        plots=True,
        save_json=True,
        project=str(output.parent),
        name=output.name,
        exist_ok=False,
    )
    per_class = {}
    for position, index in enumerate(metrics.box.ap_class_index):
        precision, recall, ap50, ap = metrics.box.class_result(position)
        name = model.names[int(index)]
        per_class[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "map50": float(ap50),
            "map5095": float(ap),
        }
    speed = {key: float(value) for key, value in metrics.speed.items()}
    latency = sum(speed.get(key, 0.0) for key in ("preprocess", "inference", "postprocess"))
    result = {
        "weights": str(weights),
        "weightsSha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "dataset": str(data.parent),
        "datasetData": str(data),
        "split": args.split,
        "imgsz": args.imgsz,
        "device": args.device,
        "maxDet": max_det,
        "hardware": platform.platform(),
        "metrics": {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map5095": float(metrics.box.map),
            "latencyMs": latency,
            "staticFps": 1000.0 / latency if latency > 0 else None,
        },
        "perClass": per_class,
        "speed": speed,
    }
    # Ultralytics creates the run directory while writing validation artifacts.
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
