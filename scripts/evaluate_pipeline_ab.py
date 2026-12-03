"""Journal raw detector and web pipeline results on a declared development cohort."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_head_detectors import (
    aggregate_metrics, compute_metrics, match_detections_to_ground_truth, parse_ground_truth,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/shwd_reviewed_v11")
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--models", nargs="+", choices=("yolov8", "yolo11"), default=["yolov8", "yolo11"])
    parser.add_argument("--pipelines", nargs="+", choices=("baseline", "camera_fast", "robust"), default=["baseline", "robust"])
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.05 <= args.confidence <= 0.95:
        parser.error("confidence must be in [0.05, 0.95]")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        parser.error("output must be a new workspace directory")
    dataset = args.dataset.resolve()
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    indexed = {row["id"]: row for row in manifest}
    selected = []
    for image_id in args.ids:
        row = indexed[image_id]
        paths = [dataset / row[key] for key in ("image", "label")]
        if any(not path.resolve().is_relative_to(dataset) for path in paths):
            raise ValueError("Unsafe source path")
        for key, path in zip(("sha256", "label_sha256"), paths):
            if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                raise ValueError(f"Source hash mismatch: {image_id}")
        selected.append(row)
    report = {
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "scope": "Development comparison; images used for diagnosis are not an independent final Test",
        "datasetManifestSha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "selection": selected, "confidence": args.confidence, "api": args.api,
        "matchingIoU": 0.5, "rows": [], "aggregate": {}, "state": "running",
        "limits": ["Small selected cohort does not certify the dataset or camera FPS",
                   "Local source hashes do not prove the server has reloaded those files"],
    }
    output.mkdir(parents=True, exist_ok=False)

    def save():
        temporary = output / "results.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(output / "results.json")

    save()
    try:
        session = requests.Session()
        for pipeline in args.pipelines:
            for model in args.models:
                for source in selected:
                    image_path = dataset / source["image"]
                    with Image.open(image_path) as image:
                        gt = parse_ground_truth(dataset / source["label"], image.width, image.height)
                    started = time.perf_counter()
                    response = session.post(
                        args.api.rstrip("/") + "/api/predict",
                        params={"model": model, "pipeline": pipeline, "confidence": args.confidence},
                        files={"file": (image_path.name, image_path.read_bytes(), "image/jpeg")}, timeout=600,
                    )
                    response.raise_for_status()
                    payload = response.json()
                    elapsed = time.perf_counter() - started
                    raw = payload["rawDetections"]
                    visible = payload["detections"]
                    if any(d["confidence"] < args.confidence for d in visible):
                        raise ValueError("Server violated caller confidence")
                    metrics = {
                        name: compute_metrics(items, gt, match_detections_to_ground_truth(items, gt))
                        for name, items in (("raw", raw), ("visible", visible))
                    }
                    report["rows"].append({
                        "id": source["id"], "sourceSplit": source["split"], "model": model,
                        "pipeline": pipeline, "httpStatus": response.status_code,
                        "elapsedSeconds": elapsed, "payload": payload, "metrics": metrics,
                    })
                    save()
                    m = metrics["visible"]
                    print(model, pipeline, source["id"], "P", m["loc_precision"], "R", m["loc_recall"],
                          "hatR", m["r_0"], "personR", m["r_1"], "seconds", round(elapsed, 3), flush=True)
        for pipeline in args.pipelines:
            for model in args.models:
                group = [r for r in report["rows"] if r["model"] == model and r["pipeline"] == pipeline]
                report["aggregate"][model + ":" + pipeline] = {
                    key: aggregate_metrics([r["metrics"][key] for r in group]) for key in ("raw", "visible")
                }
        report["state"] = "completed"
        save()
    except BaseException as exc:
        report.update(state="failed", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
