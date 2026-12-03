"""Evaluate a saved run and export real metrics compatible with the UI importer."""
import argparse
import csv
import json
import math
import platform
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _selected_dataset() -> tuple[Path, str]:
    from backend.dataset import get_dataset_root

    root = get_dataset_root().resolve()
    data = root / "data.yaml"
    manifest = root / "manifest.json"
    if not data.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"Selected reviewed dataset is incomplete: {root}")
    return data, hashlib.sha256(manifest.read_bytes()).hexdigest().lower()


def measured(value, rate=False, positive=False):
    value = float(value)
    if not math.isfinite(value) or (rate and not 0 <= value <= 1) or (positive and value <= 0):
        return None
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--device", default="0")
    parser.add_argument("--disable-cudnn", action="store_true", help="Use the stable runtime profile from the resumed baseline")
    args = parser.parse_args()
    max_det = 400
    run = args.run.resolve()
    if not (run / "shwd-run.json").is_file() or not (run / "weights/best.pt").is_file():
        parser.error("Run must contain shwd-run.json and weights/best.pt")
    try:
        data, dataset_manifest_sha = _selected_dataset()
    except FileNotFoundError as exc:
        parser.error(str(exc))
    config = json.loads((run / "shwd-run.json").read_text(encoding="utf-8"))
    if not config.get("completed") or config.get("dataset") != "SHWD":
        parser.error("Evaluate only completed SHWD training runs")
    recorded_sha = config.get("datasetManifestSha256")
    if recorded_sha != dataset_manifest_sha:
        parser.error(
            "Run was trained on a different dataset catalog; retrain before evaluating "
            f"(run={recorded_sha!r}, selected={dataset_manifest_sha!r})"
        )
    from ultralytics import YOLO
    import torch
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
    metrics = YOLO(str(run / "weights/best.pt")).val(
        data=str(data), split=args.split,
        imgsz=config["imgsz"], batch=1, device=args.device, workers=0,
        conf=0.001, iou=0.7, max_det=max_det, rect=False, plots=True, save_json=True,
        project=str(run), name=f"evaluation_{args.split}", exist_ok=True)
    import inspect
    matrix = metrics.confusion_matrix
    confusion = {
        "labels": [matrix.names[index] for index in range(matrix.nc)] + ["background"],
        "axes": {"rows": "predicted", "columns": "true"},
        "confidence": 0.001,
        "matchingIoU": inspect.signature(matrix.process_batch).parameters["iou_thres"].default,
        "nmsIoU": 0.7,
        "counts": matrix.matrix.astype(int).tolist(),
    }
    (run / f"confusion-{args.split}.json").write_text(json.dumps(confusion, indent=2), encoding="utf-8")
    latency = sum(metrics.speed.get(key, 0) for key in ("preprocess", "inference", "postprocess"))
    hardware = torch.cuda.get_device_name(int(args.device)) if args.device.isdigit() and torch.cuda.is_available() else platform.processor() or "CPU"
    per_class = {}
    for position, index in enumerate(metrics.box.ap_class_index):
        p, r, ap50, ap = metrics.box.class_result(position)
        per_class[("hat", "person")[int(index)]] = {"precision": measured(p, rate=True), "recall": measured(r, rate=True), "map50": measured(ap50, rate=True), "map5095": measured(ap, rate=True)}
    history = []
    if (run / "results.csv").is_file():
        with (run / "results.csv").open(encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                row = {k.strip(): v.strip() for k, v in raw.items()}
                history.append({"epoch": int(row["epoch"]),
                    "trainLoss": measured(sum(float(row[f"train/{loss}_loss"]) for loss in ("box", "cls", "dfl"))),
                    "valLoss": measured(sum(float(row[f"val/{loss}_loss"]) for loss in ("box", "cls", "dfl"))),
                    "map50": measured(row["metrics/mAP50(B)"], rate=True)})
    output = {"version": 1, "runs": [{"id": f"{run.name}-{args.split}",
        "model": "YOLOv8" if config["model"] == "yolov8" else "YOLO11",
        "variant": config["variant"], "split": args.split, "imgsz": config["imgsz"],
        "batch": 1, "hardware": hardware,
        "timingMethod": "Ultralytics val batch=1: preprocess+inference+postprocess ms/image; excludes loss, decoding, camera and network; reciprocal throughput, not camera FPS",
        "metrics": {"precision": measured(metrics.box.mp, rate=True), "recall": measured(metrics.box.mr, rate=True),
            "map50": measured(metrics.box.map50, rate=True), "map5095": measured(metrics.box.map, rate=True),
            "latencyMs": measured(latency, positive=True), "fps": measured(1000 / latency, positive=True) if latency > 0 else None},
        "perClass": per_class, "history": history}],
        "provenance": {"run": str(run), "weightsSha256": hashlib.sha256((run / "weights/best.pt").read_bytes()).hexdigest(),
                       "confidenceForAP": 0.001, "nmsIoU": 0.7, "maxDetections": max_det, "rect": False,
                       "speedMs": metrics.speed}}
    output["provenance"]["runtime"] = {"torch": torch.__version__, "cudnnEnabled": torch.backends.cudnn.enabled, "device": args.device}
    target = run / f"metrics-{args.split}.json"
    target.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Import into UI: {target}")


if __name__ == "__main__":
    main()
