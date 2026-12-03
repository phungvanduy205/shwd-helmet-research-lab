"""Calibrate fixed detector confidence on validation, then optionally score test.

Validation is used for threshold selection; test is only an independent final
measurement after a threshold has been selected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def _metrics(model: YOLO, data: Path, split: str, conf: float, run_dir: Path):
    result = model.val(
        data=str(data), split=split, imgsz=960, batch=4, device="0", workers=0,
        conf=conf, iou=0.7, max_det=300, rect=False, plots=False,
        save_json=False, project=str(run_dir), name=f"{split}-conf-{conf:.2f}",
        exist_ok=True, verbose=False,
    )
    per_class = {}
    for position, index in enumerate(result.box.ap_class_index):
        p, r, ap50, ap = result.box.class_result(position)
        per_class["hat" if int(index) == 0 else "person"] = {
            "precision": float(p), "recall": float(r),
            "map50": float(ap50), "map5095": float(ap),
        }
    return {
        "split": split, "confidence": conf,
        "precision": float(result.box.mp), "recall": float(result.box.mr),
        "map50": float(result.box.map50), "map5095": float(result.box.map),
        "perClass": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("yolov8", "yolo11"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/shwd_reviewed_v11/data.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", default="0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50")
    args = parser.parse_args()
    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    if not thresholds or any(not 0.0 < x < 1.0 for x in thresholds):
        parser.error("thresholds must be finite values in (0, 1)")
    args.weights = args.weights.resolve()
    args.data = args.data.resolve()
    if not args.weights.is_file() or not args.data.is_file():
        parser.error("weights/data file missing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights), task="detect")
    validation = [_metrics(model, args.data, "val", c, args.output.parent / (args.output.stem + "-runs")) for c in thresholds]
    eligible = [row for row in validation if row["precision"] >= 0.93]
    selected = max(eligible, key=lambda row: (row["recall"], row["precision"])) if eligible else max(validation, key=lambda row: row["precision"])
    test = _metrics(model, args.data, "test", selected["confidence"], args.output.parent / (args.output.stem + "-runs"))
    report = {
        "model": args.model, "weights": str(args.weights),
        "weightsSha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "data": str(args.data), "validation": validation,
        "selectedFromValidation": selected, "testAtSelectedConfidence": test,
        "selectionRule": "max validation recall among thresholds with precision >= 0.93; otherwise highest validation precision",
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"selected": selected, "test": test}, indent=2))


if __name__ == "__main__":
    main()
