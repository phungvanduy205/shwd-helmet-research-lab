"""Record real HTTP predictions on reviewed development images, never Test mAP."""
import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_reviewed_regions import score_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--confidence", type=float, nargs="+", default=[.35])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(not math.isfinite(c) or not .05 <= c <= .95 for c in args.confidence):
        parser.error("confidence must be in [0.05, 0.95]")
    fixtures = ROOT / "docs/model-quality/construction-regression-20261029"
    annotations = json.loads((fixtures / "reviewed-regions.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "scope": "Known development regressions, partial manual annotations. Not independent Test, AP or mAP.",
        "pipeline": "robust",
        "sourceSha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
            "backend/app.py", "backend/head_cascade.py", "backend/head_presence.py", "backend/helmet_verifier.py")},
        "rows": [],
    }
    for name, case in annotations["cases"].items():
        path = ROOT / case["image"]
        raw = path.read_bytes()
        for confidence in args.confidence:
            for model in ("yolov8", "yolo11"):
                response = requests.post(args.base_url + "/api/predict",
                    params={"model": model, "confidence": confidence, "pipeline": "robust"},
                    files={"file": (path.name, raw, "image/png")}, timeout=300)
                payload = response.json()
                row = {"case": name, "model": model, "confidence": confidence,
                       "inputSha256": hashlib.sha256(raw).hexdigest(),
                       "status": response.status_code, "response": payload}
                if response.ok:
                    detections = payload["detections"]
                    row["confidencePreserved"] = all(
                        confidence <= d["confidence"] <= 1
                        and d["confidence"] == d.get("rawConfidence", d["confidence"])
                        for d in detections)
                    row["binaryOnly"] = all(d["classId"] in (0, 1) for d in detections)
                    row["fullFrame"] = payload.get("robustParameters", {}).get("scanScope") == "full_frame"
                    row["reviewedRegions"] = score_case(case, detections)
                    image = Image.open(path).convert("RGB")
                    draw = ImageDraw.Draw(image)
                    for index, detection in enumerate(detections):
                        color = "lime" if detection["classId"] == 0 else "red"
                        draw.rectangle(detection["box"], outline=color, width=2)
                        draw.text(detection["box"][:2], f'{index}: {detection["label"]} {detection["confidence"]:.2f}', fill=color)
                    image.save(args.output / f"{name}-{model}-conf{confidence:.2f}.png")
                report["rows"].append(row)
                (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
                print(name, model, confidence, response.status_code, payload.get("counts"),
                      row.get("reviewedRegions"), flush=True)
    if any(row["status"] != 200 or not all(row.get(k) for k in (
        "confidencePreserved", "binaryOnly", "fullFrame")) for row in report["rows"]):
        raise SystemExit("HTTP or serving contract failed; see results.json")


if __name__ == "__main__":
    main()
