"""Isolated fixed-window head detection experiment; never activates serving.

The experiment deliberately keeps the full-frame pass and only adds overlapping
tiles.  It returns visible detections at the caller threshold; lower-confidence
proposals remain internal evidence and are never silently exposed.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from PIL import Image

from scripts.recall_tile_geometry import tile_windows
from scripts.score_reviewed_regions import iou, score_case

ROOT = Path(__file__).resolve().parents[1]


def _finite(value: object) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite detector value")
    return value


def map_candidate(box, class_id, confidence, region, image_size):
    """Map one tile box to source pixels and reject internal seam fragments."""
    if isinstance(class_id, bool) or class_id not in (0, 1):
        raise ValueError("unexpected detector class")
    score = _finite(confidence)
    if not 0 <= score <= 1:
        raise ValueError("detector confidence must be in [0, 1]")
    left, top, right, bottom = [int(v) for v in region]
    width, height = [int(v) for v in image_size]
    coords = [_finite(v) for v in box]
    if len(coords) != 4 or not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("invalid tile geometry")
    x1, y1, x2, y2 = coords
    if not (x2 > x1 and y2 > y1 and 0 <= x1 <= right - left and 0 <= y1 <= bottom - top
            and x2 <= right - left and y2 <= bottom - top):
        raise ValueError("invalid detector box")
    # A box cut by a tile boundary has incomplete context.  The original image
    # boundary is allowed because there is no missing source content there.
    eps = 1e-4
    if (x1 <= eps and left > 0) or (y1 <= eps and top > 0) \
            or (x2 >= right - left - eps and right < width) \
            or (y2 >= bottom - top - eps and bottom < height):
        return None
    mapped = [x1 + left, y1 + top, x2 + left, y2 + top]
    return {"classId": int(class_id), "confidence": score, "box": [float(v) for v in mapped]}


def _overlap(a, b):
    return iou(a["box"], b["box"])


def merge_candidates(candidates, confidence=0.0, merge_iou=0.5, max_det=400):
    if not 0 <= float(confidence) <= 1 or not 0 < float(merge_iou) <= 1:
        raise ValueError("invalid confidence or merge IoU")
    if type(max_det) is not int or max_det < 1:
        raise ValueError("max_det must be a positive integer")
    ranked = [dict(item) for item in candidates if _finite(item["confidence"]) >= float(confidence)]
    ranked.sort(key=lambda item: item["confidence"], reverse=True)
    kept = []
    for item in ranked:
        if any(_overlap(item, existing) >= float(merge_iou) for existing in kept):
            continue
        kept.append(item)
        if len(kept) >= int(max_det):
            break
    return kept


def _as_list(values):
    if hasattr(values, "tolist"):
        values = values.tolist()
    return values


def _raw_boxes(result):
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    if hasattr(boxes, "cpu"):
        boxes = boxes.cpu()
    xyxy = _as_list(getattr(boxes, "xyxy", []))
    classes = _as_list(getattr(boxes, "cls", []))
    scores = _as_list(getattr(boxes, "conf", []))
    if len(xyxy) != len(classes) or len(xyxy) != len(scores):
        raise ValueError("detector box fields have different lengths")
    return [(box, cls, score) for box, cls, score in zip(xyxy, classes, scores)]


def predict_tiled(model, image: Image.Image, *, tile_size=640, overlap=0.20,
                  tile_imgsz=640, full_imgsz=960, discovery_confidence=0.05, confidence=0.35,
                  device="0", merge_iou=0.50, max_det=400):
    """Run full-frame plus overlapping tiles and return bounded evidence."""
    width, height = image.size
    if (width <= 0 or height <= 0 or tile_size <= 0 or tile_imgsz < 32 or tile_imgsz % 32
            or full_imgsz < 32 or full_imgsz % 32):
        raise ValueError("invalid image or tile settings")
    for value, name in ((overlap, "overlap"), (discovery_confidence, "discovery_confidence"), (confidence, "confidence")):
        value = float(value)
        if not math.isfinite(value) or not (0 <= value < 1):
            raise ValueError(f"invalid {name}")
    if not 0 < merge_iou <= 1 or max_det < 1:
        raise ValueError("invalid merge or max_det")
    windows = tile_windows(width, height, tile_size, overlap)
    full = (0, 0, width, height)
    windows = [full] + [window for window in windows if window != full]
    all_candidates = []
    started = time.perf_counter()
    for window in windows:
        crop = image if window == full else image.crop(window)
        output = model.predict(crop, imgsz=full_imgsz if window == full else tile_imgsz, conf=float(discovery_confidence),
                               iou=0.7, max_det=max_det, rect=False, device=device, verbose=False)[0]
        for box, class_id, score in _raw_boxes(output):
            mapped = map_candidate(box, class_id, score, window, (width, height))
            if mapped is not None:
                all_candidates.append(mapped)
    visible = merge_candidates(all_candidates, confidence=confidence,
                                merge_iou=merge_iou, max_det=max_det)
    return {"detections": visible, "proposals": all_candidates, "passes": len(windows),
            "latencyMs": round((time.perf_counter() - started) * 1000, 2),
            "tileSize": tile_size, "overlap": overlap, "tileImgsz": tile_imgsz, "fullImgsz": full_imgsz,
            "discoveryConfidence": discovery_confidence, "confidence": confidence,
            "mergeIoU": merge_iou}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=ROOT / "docs/model-quality/construction-regression-20261029/reviewed-regions.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--tile-imgsz", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=.25)
    parser.add_argument("--confidence", type=float, default=.35)
    parser.add_argument("--discovery-confidence", type=float, default=.05)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    from ultralytics import YOLO
    model = YOLO(str(args.weights.resolve()), task="detect")
    data = json.loads(args.annotations.read_text(encoding="utf-8"))
    report = {"status": "running", "weights": str(args.weights.resolve()), "cases": {}}
    args.output.mkdir(parents=True)
    for name, case in data["cases"].items():
        with Image.open(ROOT / case["image"]) as source:
            image = source.convert("RGB")
        result = predict_tiled(model, image, tile_size=args.tile_size, overlap=args.overlap,
                               tile_imgsz=args.tile_imgsz, discovery_confidence=args.discovery_confidence,
                               confidence=args.confidence, device=args.device)
        report["cases"][name] = {**result, "score": score_case(case, result["detections"], iou_threshold=.5)}
    report["status"] = "completed"
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({name: row["score"] for name, row in report["cases"].items()}, indent=2))


if __name__ == "__main__":
    main()
