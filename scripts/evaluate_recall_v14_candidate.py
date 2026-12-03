"""Evaluate an inactive V14 checkpoint on frozen Val/Test with explicit metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.score_frozen_predictions import score_cache


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * quantile
    lo = math.floor(pos)
    return ordered[lo] + (ordered[math.ceil(pos)] - ordered[lo]) * (pos - lo)


def save_report(output: Path, report: dict) -> None:
    temp = output.with_suffix(".json.tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    os.replace(temp, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu", help="Inference device (cpu or CUDA index).")
    parser.add_argument("--fixed-confidence", type=float, default=.35)
    args = parser.parse_args()
    if not args.name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.name):
        parser.error("Name must contain only letters, digits, underscores or hyphens")

    weights = Path(args.weights).resolve()
    dataset = Path(args.dataset_root).resolve()
    data = dataset / "data.yaml"
    manifest = dataset / "manifest.json"
    if not weights.is_file() or not data.is_file() or not manifest.is_file():
        raise FileNotFoundError("weights, data.yaml and manifest.json are required")
    output = ROOT / "docs" / "reports" / f"{args.name}.json"
    if output.exists():
        raise FileExistsError(output)
    if not math.isfinite(args.fixed_confidence) or not .001 <= args.fixed_confidence <= 1:
        parser.error("Fixed confidence must be finite and in [0.001,1]")
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if model.names != {0: "hat", 1: "person"}:
        raise ValueError(f"Unexpected checkpoint ontology: {model.names}")
    coverage = {}
    batch_wall_ms = []
    batch_start = None

    def on_batch_start(validator):
        nonlocal batch_start
        batch_start = time.perf_counter()

    def on_batch_end(validator):
        if batch_start is not None:
            batch_wall_ms.append((time.perf_counter() - batch_start) * 1000)

    def on_val_end(validator):
        coverage.update(imagesSeen=int(validator.seen),
                        filenames=sorted(validator.metrics.box.image_metrics))
        # Preserve an empty cache too; the upstream saver skips all-empty predictions.
        with (validator.save_dir / "fixed-confidence-predictions.json").open("x", encoding="utf-8") as handle:
            json.dump(validator.jdict, handle, allow_nan=False)

    model.add_callback("on_val_batch_start", on_batch_start)
    model.add_callback("on_val_batch_end", on_batch_end)
    model.add_callback("on_val_end", on_val_end)
    report = {
        "status": "running",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(weights.relative_to(ROOT)),
        "checkpointSha256": sha256(weights),
        "dataset": str(dataset),
        "manifestSha256": sha256(manifest),
        "imgsz": args.imgsz,
        "batch": 1,
        "device": args.device,
        "confidenceForAP": 0.001,
        "iouForNms": 0.7,
        "maxDet": 400,
        "classes": {"0": "hat", "1": "person"},
        "fixedConfidence": args.fixed_confidence,
        "acceptance": "NOT_ACCEPTED; old/new HTTP/web and baseline comparison remain required",
        "dataYamlSha256": sha256(data),
        "splits": {},
    }
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    try:
        evaluate_splits(model, args, output, report, weights, dataset, data, manifest, coverage, batch_wall_ms)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save_report(output, report)
        raise


def evaluate_splits(model, args, output, report, weights, dataset, data, manifest, coverage, batch_wall_ms):
    for split in ("val", "test"):
        coverage.clear()
        batch_wall_ms.clear()
        started = time.perf_counter()
        metrics = model.val(
            data=str(data), split=split, imgsz=args.imgsz, batch=1, device=args.device,
            workers=0, conf=0.001, iou=0.7, max_det=400, rect=False,
            plots=False, save_json=True, project=str(ROOT / "runs" / "v14_eval"),
            name=f"{args.name}_{split}", exist_ok=False,
        )
        predictions = Path(metrics.save_dir) / "fixed-confidence-predictions.json"
        fixed = score_cache(dataset, split, predictions, args.fixed_confidence, report["manifestSha256"])
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        expected_names = sorted(Path(row["image"]).name for row in rows if row["split"] == split)
        if coverage.get("imagesSeen") != len(expected_names) or coverage.get("filenames") != expected_names:
            raise RuntimeError("Validator did not cover the exact frozen split")
        if len(batch_wall_ms) != len(expected_names):
            raise RuntimeError("Batch=1 timing coverage mismatch")
        if (sha256(weights) != report["checkpointSha256"]
                or sha256(data) != report["dataYamlSha256"]):
            raise RuntimeError("Checkpoint or evaluation configuration changed")
        per_class = {}
        for pos, idx in enumerate(metrics.box.ap_class_index):
            p, r, ap50, ap = metrics.box.class_result(pos)
            per_class[("hat", "person")[int(idx)]] = {
                "precision": float(p),
                "recall": float(r),
                "map50": float(ap50),
                "map5095": float(ap),
            }
        report["splits"][split] = {
            "perClass": per_class,
            "map50": float(metrics.box.map50),
            "map5095": float(metrics.box.map),
            "speedMs": {k: float(v) for k, v in metrics.speed.items()},
            "wallSeconds": round(time.perf_counter() - started, 3),
            "saveDir": str(metrics.save_dir),
            "coverage": coverage.copy(),
            "fixedOperatingPoint": fixed,
            "validationBatchWallMs": {
                "p50": percentile(batch_wall_ms, .5), "p95": percentile(batch_wall_ms, .95),
                "count": len(batch_wall_ms),
                "scope": "Batch=1 validation callback wall time including metric updates; excludes decoding, warmup, HTTP and camera. AP confidence=0.001; not operational latency at fixed confidence.",
            },
        }
        save_report(output, report)
    report["status"] = "completed"
    report["completedAt"] = datetime.now(timezone.utc).isoformat()
    save_report(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
