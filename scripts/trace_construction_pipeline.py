"""Trace local development inference stages; never changes serving configuration."""
import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/model-quality/construction-regression-20261029"


def trace_case(app, presence, case, model, confidence, iou):
    from scripts.score_reviewed_regions import score_case

    raw_img_path = Path(case["image"])
    resolved_img = (raw_img_path if raw_img_path.is_absolute() else (ROOT / raw_img_path)).resolve()
    raw = resolved_img.read_bytes()
    captured = {}
    presence_calls = []
    classify = app.classify_proposals
    associate = app.associate_with_baseline
    filter_regions = presence.filter_head_regions

    def traced_classify(image, proposals, **kwargs):
        captured["proposals"] = copy.deepcopy(proposals)
        results = classify(image, proposals, **kwargs)
        captured["classified"] = copy.deepcopy(results)
        return results

    def traced_associate(**kwargs):
        results = associate(**kwargs)
        captured["associated"] = copy.deepcopy(results)
        return results

    def traced_presence(*pos, **kwargs):
        accepted, rejected = filter_regions(*pos, **kwargs)
        presence_calls.append({"accepted": copy.deepcopy(accepted), "rejected": copy.deepcopy(rejected)})
        captured["presenceAccepted"] = copy.deepcopy(accepted)
        captured["presenceRejected"] = copy.deepcopy(rejected)
        return accepted, rejected

    with patch.object(app, "classify_proposals", traced_classify), \
            patch.object(app, "associate_with_baseline", traced_associate), \
            patch.object(presence, "filter_head_regions", traced_presence):
        response = app.infer(raw, model, confidence, "robust")
    captured["final"] = response["detections"]
    stages = {name: score_case(case, detections, iou_threshold=iou) for name, detections in captured.items()}
    return {
        "scores": stages,
        "stages": captured,
        "response": response,
        "presenceCalls": presence_calls,
        "inputSha256": hashlib.sha256(raw).hexdigest().lower(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("yolov8", "yolo11"), default="yolo11")
    parser.add_argument("--confidence", type=float, default=.35)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="Same device selection as the web service")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DIRECTORY / "reviewed-regions.json",
        help="Path to reviewed regions annotations JSON (default: docs/.../reviewed-regions.json)",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=None,
        help="Case name to trace (repeatable, defaults to distant-workers if omitted)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU matching threshold for score_case (default: 0.50)",
    )
    args = parser.parse_args()

    if (
        isinstance(args.confidence, bool)
        or not isinstance(args.confidence, (int, float))
        or not math.isfinite(args.confidence)
        or not (0.0 < args.confidence <= 1.0)
    ):
        raise ValueError(f"confidence must be finite in (0, 1], got {args.confidence!r}")

    if (
        isinstance(args.iou, bool)
        or not isinstance(args.iou, (int, float))
        or not math.isfinite(args.iou)
        or not (0.0 < args.iou <= 1.0)
    ):
        raise ValueError(f"iou must be finite in (0, 1], got {args.iou!r}")

    ann_path = Path(args.annotations).resolve()
    if not ann_path.is_file():
        raise FileNotFoundError(f"Annotations file not found: {ann_path}")

    try:
        annotations = json.loads(ann_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse annotations JSON at {ann_path}: {exc}") from exc

    if not isinstance(annotations, dict):
        raise ValueError(f"Annotations root must be an object, got {type(annotations).__name__}")

    cases = annotations.get("cases")
    if not isinstance(cases, dict):
        raise ValueError(f"Annotations 'cases' must be an object, got {type(cases).__name__}")

    if args.case is None or len(args.case) == 0:
        requested_cases = ["distant-workers"]
    else:
        requested_cases = args.case

    if len(requested_cases) != len(set(requested_cases)):
        raise ValueError(f"Duplicate requested cases detected: {requested_cases}")

    for case_name in requested_cases:
        if case_name not in cases:
            raise ValueError(
                f"Requested case '{case_name}' not found in annotations cases (available: {sorted(cases.keys())})"
            )
        c_dict = cases[case_name]
        if not isinstance(c_dict, dict) or "image" not in c_dict or not isinstance(c_dict["image"], str):
            raise ValueError(f"Case '{case_name}' missing valid 'image' string")
        raw_img_path = Path(c_dict["image"])
        resolved_img = (raw_img_path if raw_img_path.is_absolute() else (ROOT / raw_img_path)).resolve()
        try:
            resolved_img.relative_to(ROOT.resolve())
        except ValueError as exc:
            raise ValueError(f"Case '{case_name}' image path escapes ROOT: {resolved_img}") from exc
        if not resolved_img.is_file():
            raise FileNotFoundError(f"Case '{case_name}' image file not found: {resolved_img}")

    ann_sha = hashlib.sha256(ann_path.read_bytes()).hexdigest().lower()

    os.environ["SHWD_INFERENCE_DEVICE"] = args.device
    import torch
    import backend.app as app
    import backend.head_presence as presence

    torch.set_num_threads(4)

    rows = []
    for case_name in requested_cases:
        case_dict = cases[case_name]
        result = trace_case(app, presence, case_dict, args.model, args.confidence, args.iou)
        rows.append({
            "case": case_name,
            "model": args.model,
            "confidence": args.confidence,
            "matchingIoU": args.iou,
            "inputSha256": result["inputSha256"],
            "scores": result["scores"],
            "stages": result["stages"],
            "response": result["response"],
            "presenceCalls": result["presenceCalls"],
        })

    if len(requested_cases) == 1:
        out_payload = {
            "scope": "Development trace on partial reviewed regions; not independent Test",
            "measuredAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": args.device,
            "model": args.model,
            "confidence": args.confidence,
            "matchingIoU": args.iou,
            "annotationSha256": ann_sha,
            "case": requested_cases[0],
            "inputSha256": rows[0]["inputSha256"],
            "scores": rows[0]["scores"],
            "stages": rows[0]["stages"],
            "response": rows[0]["response"],
            "presenceCalls": rows[0]["presenceCalls"],
            "rows": rows,
        }
    else:
        out_payload = {
            "scope": "Development trace on partial reviewed regions; not independent Test",
            "measuredAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": args.device,
            "model": args.model,
            "confidence": args.confidence,
            "matchingIoU": args.iou,
            "annotationSha256": ann_sha,
            "rows": rows,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_payload, indent=2, allow_nan=False), encoding="utf-8")

    for row in rows:
        if len(rows) > 1:
            print(f"=== Case: {row['case']} ({row['model']}) ===", flush=True)
        for name, score in row["scores"].items():
            print(
                name,
                len(row["stages"][name]),
                "located",
                score["locatedReviewedObjects"],
                "correct class",
                score["correctlyClassifiedReviewedObjects"],
                "negative hits",
                len(score["negativeRegionHits"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
