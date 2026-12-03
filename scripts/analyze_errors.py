"""Post-training test error audit at the application's fixed confidence threshold."""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    a = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    b = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    return intersection / (a + b - intersection + 1e-9)


def match_boxes(ground_truth, predictions, threshold=0.5):
    """Confidence-ordered, class-aware one-to-one matching at one operating point."""
    matched = set()
    counts = {key: {"tp": 0, "fp": 0, "fn": 0} for key in ("hat", "person")}
    for prediction in sorted(predictions, key=lambda item: item["confidence"], reverse=True):
        candidates = [(iou(prediction["box"], gt["box"]), index) for index, gt in enumerate(ground_truth)
                      if index not in matched and gt["classId"] == prediction["classId"]]
        overlap, index = max(candidates, default=(0, -1))
        label = ("hat", "person")[prediction["classId"]]
        if overlap >= threshold:
            matched.add(index)
            counts[label]["tp"] += 1
        else:
            counts[label]["fp"] += 1
    for index, gt in enumerate(ground_truth):
        if index not in matched:
            counts[("hat", "person")[gt["classId"]]]["fn"] += 1
    return counts


def read_labels(path, width, height):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cls, x, y, w, h = map(float, line.split())
        boxes.append({"classId": int(cls), "box": [(x - w / 2) * width, (y - h / 2) * height,
                                                       (x + w / 2) * width, (y + h / 2) * height]})
    return boxes


def draw_panel(image, boxes, title):
    panel = image.copy().convert("RGB")
    draw = ImageDraw.Draw(panel)
    for item in boxes:
        color = "#14b87a" if item["classId"] == 0 else "#ed4242"
        draw.rectangle(item["box"], outline=color, width=max(1, image.width // 500))
    panel.thumbnail((700, 600))
    result = Image.new("RGB", (panel.width, panel.height + 30), "white")
    result.paste(panel, (0, 30))
    ImageDraw.Draw(result).text((8, 8), title, fill="black")
    return result


def benchmark_predict(model, images, imgsz, device, confidence):
    import torch
    from datetime import datetime, timezone

    def gpu_telemetry():
        if device == "cpu":
            return None
        import csv
        import subprocess
        try:
            measured = subprocess.run(["nvidia-smi", "-i", str(device),
                "--query-gpu=pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
            values = next(csv.reader(measured.stdout.splitlines()))
            return dict(zip(("pstate", "smMHz", "memoryMHz", "temperatureC", "powerWatts"),
                            [value.strip() for value in values]))
        except (OSError, subprocess.SubprocessError, StopIteration):
            return None

    def ac_power():
        import os
        if os.name != "nt":
            return None
        import ctypes
        class Power(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte),
                        ("percent", ctypes.c_ubyte), ("status", ctypes.c_ubyte),
                        ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
        value = Power()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(value)) and value.ac != 255:
            return bool(value.ac)
        return None

    timings = []
    power_start = ac_power()
    gpu_start = gpu_telemetry()
    benchmark_images = [Image.open(path).convert("RGB") for path in images[:100]]
    try:
        for index in range(110):
            image = benchmark_images[index % len(benchmark_images)]
            if torch.cuda.is_available() and device != "cpu":
                torch.cuda.synchronize()
            started = time.perf_counter()
            result = model.predict(image, imgsz=imgsz, conf=confidence, iou=0.7,
                                   max_det=300, rect=False, device=device, verbose=False)[0]
            result.boxes.xyxy.cpu().tolist()
            result.boxes.cls.cpu().tolist()
            result.boxes.conf.cpu().tolist()
            if torch.cuda.is_available() and device != "cpu":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            if index >= 10:
                timings.append(elapsed)
    finally:
        for image in benchmark_images:
            image.close()
    return {"warmup": 10, "measurements": 100, "batch": 1,
            "method": "PIL RGB decoded test images to boxes on CPU; synchronized GPU; excludes disk, JPEG decode, HTTP and display",
            "meanMs": statistics.mean(timings), "medianMs": statistics.median(timings),
            "p95Ms": float(np.percentile(timings, 95)), "fps": 1000 / statistics.mean(timings),
            "measuredAt": datetime.now(timezone.utc).isoformat(),
            "acPowerStart": power_start, "acPowerEnd": ac_power(),
            "gpuTelemetryStart": gpu_start, "gpuTelemetryEnd": gpu_telemetry()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--benchmark-only", action="store_true", help="Refresh timing while preserving test error predictions")
    args = parser.parse_args()
    if not 0.05 <= args.confidence <= 0.95:
        parser.error("confidence must be between 0.05 and 0.95")
    run = args.run.resolve()
    config = json.loads((run / "shwd-run.json").read_text(encoding="utf-8"))
    from backend.dataset import get_dataset_root
    dataset = get_dataset_root().resolve()
    manifest = dataset / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Selected reviewed dataset is incomplete: {dataset}")
    selected_sha = hashlib.sha256(manifest.read_bytes()).hexdigest().lower()
    recorded_sha = str(config.get("datasetManifestSha256", "")).lower()
    if recorded_sha != selected_sha:
        raise ValueError(
            "Run and selected dataset do not match; refusing error analysis "
            f"(run={recorded_sha!r}, selected={selected_sha!r})"
        )
    import torch
    from ultralytics import YOLO
    model = YOLO(str(run / "weights/best.pt"))
    images = sorted(path for path in (dataset / "images/test").iterdir() if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
    output = run / "error-analysis"
    output.mkdir(exist_ok=True)
    if args.benchmark_only:
        target = output / "summary.json"
        summary = json.loads(target.read_text(encoding="utf-8"))
        summary["benchmark"] = benchmark_predict(model, images, config["imgsz"], args.device, args.confidence)
        from full_workflow import atomic_json
        atomic_json(target, summary)
        print(json.dumps(summary["benchmark"], indent=2))
        return
    totals = {key: {"tp": 0, "fp": 0, "fn": 0} for key in ("hat", "person")}
    rows = []
    for start in range(0, len(images), 8):
        paths = images[start:start + 8]
        results = model.predict([str(path) for path in paths], imgsz=config["imgsz"],
                                conf=args.confidence, iou=0.7, max_det=300, rect=False, device=args.device, verbose=False)
        for path, result in zip(paths, results):
            height, width = result.orig_shape
            gt = read_labels(dataset / "labels/test" / f"{path.stem}.txt", width, height)
            predictions = [{"classId": int(cls), "confidence": float(score), "box": box}
                           for cls, score, box in zip(result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.xyxy.cpu().tolist())]
            counts = match_boxes(gt, predictions)
            for cls in totals:
                for metric in totals[cls]:
                    totals[cls][metric] += counts[cls][metric]
            errors = sum(counts[cls][key] for cls in totals for key in ("fp", "fn"))
            rows.append({"image": path.name, "errors": errors, "counts": counts,
                         "groundTruth": gt, "predictions": predictions})
    ranked = sorted(rows, key=lambda row: (-row["errors"], row["image"]))
    for index, row in enumerate(ranked[:8]):
        with Image.open(dataset / "images/test" / row["image"]) as image:
            left = draw_panel(image, row["groundTruth"], "GROUND TRUTH | green: hat / red: no helmet")
            right = draw_panel(image, row["predictions"], "PREDICTION | conf=0.35, NMS IoU=0.7")
            canvas = Image.new("RGB", (left.width + right.width, max(left.height, right.height)), "white")
            canvas.paste(left, (0, 0))
            canvas.paste(right, (left.width, 0))
            row["preview"] = f"case-{index + 1:02d}.jpg"
            canvas.save(output / row["preview"], quality=90)
    benchmark = benchmark_predict(model, images, config["imgsz"], args.device, args.confidence)
    for counts in totals.values():
        counts["precision"] = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else 0
        counts["recall"] = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else 0
    summary = {"model": config["model"], "split": "test", "images": len(images),
               "confidence": args.confidence, "matchingIoU": 0.5, "nmsIoU": 0.7, "maxDetections": 300, "rect": False,
               "matchingMethod": "greedy confidence-ordered one-to-one, same class; fixed operating point, not AP",
               "perClass": totals, "imagesWithErrors": sum(row["errors"] > 0 for row in rows),
               "worstCases": [{key: value for key, value in row.items() if key not in ("groundTruth", "predictions")} for row in ranked[:8]],
               "parameters": sum(parameter.numel() for parameter in model.model.parameters()),
               "weightsMB": (run / "weights/best.pt").stat().st_size / 1024 ** 2,
               "benchmark": benchmark}
    (output / "predictions.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
