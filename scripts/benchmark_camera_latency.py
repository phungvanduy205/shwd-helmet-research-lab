"""Measure warm camera inference latency on a fixed labeled cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import infer

DEFAULT_OUT = ROOT / "runs/camera_benchmark_20261031"


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + bb - inter
    return inter / union if union else 0.0


def ground_truth(image_path: Path, width: int, height: int) -> list[tuple[int, list[float]]]:
    label_path = ROOT / "datasets/shwd_reviewed_v11/labels/val" / f"{image_path.stem}.txt"
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        cls, x, y, w, h = map(float, line.split())
        rows.append((int(cls), [(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height]))
    return rows


def score(predictions: list[dict], truth: list[tuple[int, list[float]]]) -> tuple[int, int, int]:
    used: set[int] = set()
    tp = fp = 0
    for detection in sorted(predictions, key=lambda item: float(item.get("confidence", 0.0)), reverse=True):
        best_index, best_iou = -1, 0.0
        for index, (cls, box) in enumerate(truth):
            if index in used or cls != detection.get("classId"):
                continue
            overlap = iou(detection["box"], box)
            if overlap > best_iou:
                best_index, best_iou = index, overlap
        if best_index >= 0 and best_iou >= 0.5:
            used.add(best_index)
            tp += 1
        else:
            fp += 1
    return tp, fp, len(truth) - len(used)


def parse_pipelines(value: str) -> list[str]:
    allowed = ("baseline", "camera_fast", "robust")
    items = [p.strip() for p in value.split(",") if p.strip()]
    if not items:
        raise argparse.ArgumentTypeError("pipelines list cannot be empty")
    for item in items:
        if item not in allowed:
            raise argparse.ArgumentTypeError(
                f"invalid pipeline '{item}'; allowed choices are: {', '.join(allowed)}"
            )
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark camera latency across inference pipelines.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output directory path for benchmark reports (default: runs/camera_benchmark_20261031).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=12,
        help="Number of validation cohort images (min 4, default: 12).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8",
        choices=["yolov8", "yolo11"],
        help="Detection model to benchmark (yolov8 or yolo11, default: yolov8).",
    )
    parser.add_argument(
        "--pipelines",
        type=parse_pipelines,
        default=["baseline", "camera_fast"],
        help="Comma-separated pipelines to benchmark (default: baseline,camera_fast; robust is optional only if explicitly requested).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Confidence threshold for predictions (default: 0.35).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    images = sorted((ROOT / "datasets/shwd_reviewed_v11/images/val").glob("*.jpg"))[: max(4, args.count)]
    if len(images) < 4:
        raise RuntimeError("need at least four validation images")
    out.mkdir(parents=True)
    report = {
        "scope": "local warm camera backend latency benchmark",
        "cohortCount": len(images),
        "model": args.model,
        "confidence": args.confidence,
        "pipelines": {},
    }
    for pipeline in args.pipelines:
        samples = []
        totals = [0, 0, 0]
        for image_path in images:
            with Image.open(image_path) as image:
                width, height = image.size
            raw = image_path.read_bytes()
            started = time.perf_counter()
            response = infer(raw, args.model, args.confidence, pipeline)
            elapsed = (time.perf_counter() - started) * 1000.0
            tp, fp, fn = score(response["detections"], ground_truth(image_path, width, height))
            samples.append({
                "image": image_path.name,
                "latencyMs": float(response["latencyMs"]),
                "elapsedMs": elapsed,
                "detections": len(response["detections"]),
            })
            totals[0] += tp
            totals[1] += fp
            totals[2] += fn
        warm = [sample["latencyMs"] for sample in samples[1:]]
        # Use nearest-rank P95 so a small cohort never reports a value below
        # the slowest observed warm sample.
        p95_index = max(0, math.ceil(len(warm) * 0.95) - 1)
        report["pipelines"][pipeline] = {
            "warmupExcluded": True,
            "meanLatencyMs": statistics.mean(warm),
            "p95LatencyMs": sorted(warm)[p95_index],
            "fpsFromMeanLatency": 1000.0 / statistics.mean(warm),
            "tp": totals[0],
            "fp": totals[1],
            "fn": totals[2],
            "samples": samples,
        }
    report["pipelineDescriptions"] = {
        "baseline": "Full-frame 640px single pass with standard verification.",
        "camera_fast": "Full-frame 640px native single pass; FP16 is used only when SHWD_CAMERA_FP16 is explicitly enabled.",
        "robust": "Multi-crop / multi-tile head semantic cascade pipeline used for static image uploads.",
    }
    report["limitations"] = [
        "Local synchronous backend benchmark; measures predict/verify/project latency.",
        "Excludes client browser MediaStream capture, HTML5 Canvas draw, JPEG encoding, HTTP transport, and SVG rendering.",
        "The first cohort image is excluded from latency statistics because it includes warm-up overhead.",
        "The cohort is validation data from shwd_reviewed_v11, not unseen real-world evidence.",
        "camera_fast is a full-frame native 640px pass and transport width is measured by the frontend, not by this backend script.",
    ]
    report["datasetManifestSha256"] = hashlib.sha256(
        (ROOT / "datasets/shwd_reviewed_v11/manifest.json").read_bytes()
    ).hexdigest()
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Camera latency benchmark",
        "",
        f"Cohort: {len(images)} validation images; warm-up image excluded from latency statistics.",
        f"Model: {args.model}",
        "",
        "| Pipeline | Mean latency | P95 latency | FPS from mean | TP | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pipeline, data in report["pipelines"].items():
        lines.append(
            f"| {pipeline} | {data['meanLatencyMs']:.1f} ms | {data['p95LatencyMs']:.1f} ms | {data['fpsFromMeanLatency']:.2f} | {data['tp']} | {data['fp']} | {data['fn']} |"
        )
    lines += [
        "",
        "`camera_fast` is a full-frame native 640px pass and transport width is measured by the frontend, not by this backend script.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


