"""Audit saved validation predictions and replay a no-helmet case via the live API."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_errors import match_boxes, read_labels

THRESHOLDS = (0.35, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validation_sweep(run, dataset):
    predictions_path = run / "evaluation_val/predictions.json"
    metadata = json.loads((run / "metrics-val.json").read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    images = {p.name: p for p in (dataset / "images/val").iterdir()
              if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    if not images:
        raise ValueError("Validation images are missing")
    for row in json.loads(predictions_path.read_text(encoding="utf-8")):
        name = row["file_name"]
        if name not in images or row["category_id"] not in (1, 2):
            raise ValueError("Expected validation file names and Ultralytics category IDs 1=hat, 2=person")
        score = float(row["score"])
        x, y, w, h = map(float, row["bbox"])
        if not all(map(math.isfinite, (score, x, y, w, h))) or not 0 <= score <= 1 or min(w, h) < 0:
            raise ValueError("Invalid serialized prediction")
        if score >= THRESHOLDS[0]:
            grouped[name].append({"classId": row["category_id"] - 1,
                                  "confidence": score, "box": [x, y, x + w, y + h]})
    totals = {threshold: {label: {"tp": 0, "fp": 0, "fn": 0}
                         for label in ("hat", "person")} for threshold in THRESHOLDS}
    for name, path in images.items():
        with Image.open(path) as image:
            width, height = image.size
        truth = read_labels(dataset / "labels/val" / f"{path.stem}.txt", width, height)
        for threshold in THRESHOLDS:
            counts = match_boxes(truth, [p for p in grouped[name] if p["confidence"] >= threshold])
            for label, values in counts.items():
                for metric, value in values.items():
                    totals[threshold][label][metric] += value
    rows = []
    for threshold, labels in totals.items():
        for label, counts in labels.items():
            tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
            rows.append({"confidence": threshold, "class": label, **counts,
                         "precision": tp / (tp + fp) if tp + fp else None,
                         "recall": tp / (tp + fn) if tp + fn else None})
    return {"model": metadata["runs"][0]["model"], "split": "val", "images": len(images), "matchingIoU": 0.5,
            "method": "Confidence-ordered class-aware one-to-one matching; not AP",
            "source": str(predictions_path), "predictionsSha256": sha256(predictions_path),
            "weightsSha256": metadata["provenance"]["weightsSha256"],
            "caveat": "Cached predictions have rounded scores/boxes; NMS=0.7, max_det=300. No test-set tuning.",
            "rows": rows}


def replay_case(case_path, model, api):
    import requests
    case = json.loads(case_path.read_text(encoding="utf-8"))
    if case.get("expectedHatCount") != 0:
        raise ValueError("This image-level check requires an explicitly verified zero-helmet case")
    image = (case_path.parent / case["image"]).resolve()
    if not image.is_relative_to(case_path.parent.resolve()):
        raise ValueError("Case image must be inside its case directory")
    health = requests.get(f"{api}/api/health", timeout=30)
    health.raise_for_status()
    readiness = health.json()["models"][model]
    if not readiness["ready"]:
        raise ValueError(f"Model {model} is not registered/ready: {readiness['detail']}")
    with image.open("rb") as handle:
        response = requests.post(f"{api}/api/predict", params={"model": model, "confidence": 0.05},
                                 files={"file": (image.name, handle, "image/png")}, timeout=120)
    response.raise_for_status()
    prediction = response.json()
    hats = [box for box in prediction["detections"] if box["classId"] == 0]
    return {"case": case["case"], "model": model, "device": readiness.get("device"),
            "image": str(image), "imageSha256": sha256(image), "expectedHatCount": 0,
            "scope": "Zero-helmet image-level regression only; person recall is not evaluated",
            "rawPrediction": prediction,
            "rows": [{"confidence": t, "falseHatDetections": sum(box["confidence"] >= t for box in hats),
                      "passed": not any(box["confidence"] >= t for box in hats)} for t in THRESHOLDS]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/shwd_yolo_v1")
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--model", choices=("yolov8", "yolo11"), required=True)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing results are preserved")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    validation = validation_sweep(args.run.resolve(), args.dataset.resolve())
    if validation["model"].lower() != args.model:
        parser.error("Validation run and live model must have the same architecture")
    audit = {"createdAt": datetime.now(timezone.utc).isoformat(),
             "validation": validation,
             "case": replay_case(args.case.resolve(), args.model, args.api.rstrip("/")),
             "weightsChanged": False, "liveThresholdChanged": False}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "quality-audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    rows = audit["validation"]["rows"]
    with (args.output / "validation-thresholds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"validationHat": [row for row in rows if row["class"] == "hat"],
                      "case": audit["case"]["rows"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
