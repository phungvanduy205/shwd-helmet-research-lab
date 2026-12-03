"""Exercise the running API on known development regressions, never Test metrics."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/model-quality/construction-regression-20261029"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reviewed-http-regression")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--confidence", type=float, default=.35)
    args = parser.parse_args()
    source = json.loads((DIRECTORY / "final-http-regression.json").read_text())
    inputs = {row["case"]: row["input"] for row in source["rows"]}
    report = {"scope": "actual local HTTP development regression; not independent Test or detector mAP", "confidence": args.confidence, "pipeline": "robust", "rows": []}
    for name, relative in inputs.items():
        path = ROOT / relative
        raw = path.read_bytes()
        for model in ("yolov8", "yolo11"):
            started = time.perf_counter()
            response = requests.post(args.base_url + "/api/predict", params={"model": model, "confidence": args.confidence, "pipeline": "robust"}, files={"file": (path.name, raw, "image/png")}, timeout=300)
            payload = response.json()
            detections = payload.get("detections", [])
            row = {"case": name, "model": model, "input": relative, "inputSha256": hashlib.sha256(raw).hexdigest(), "status": response.status_code, "wallSeconds": round(time.perf_counter()-started, 3), "response": payload}
            row["confidencePreserved"] = all(d["confidence"] >= args.confidence and d["confidence"] == d.get("rawConfidence", d["confidence"]) for d in detections)
            row["binaryOnly"] = all(d["classId"] in (0, 1) for d in detections)
            row["scanScope"] = payload.get("robustParameters", {}).get("scanScope")
            if name == "two-white-hardhats":
                row["knownCountRegressionPassed"] = payload.get("counts") == {"hat": 2, "person": 0}
            elif name != "distant-workers":
                row["knownCountRegressionPassed"] = payload.get("counts", {}).get("hat") == 0
            else:
                row["knownCountRegressionPassed"] = None
            report["rows"].append(row)
            (DIRECTORY / (args.output + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            image = Image.open(path).convert("RGB")
            drawing = ImageDraw.Draw(image)
            for index, det in enumerate(detections):
                color = "lime" if det["classId"] == 0 else "red"
                drawing.rectangle(det["box"], outline=color, width=2)
                drawing.text(det["box"][:2], f'{index}: {det["classId"]} {det["confidence"]:.2f}', fill=color)
            image.save(DIRECTORY / f"{args.output}-{model}-{name}.png")
            print(name, model, response.status_code, payload.get("counts"), "known regression", row["knownCountRegressionPassed"], flush=True)


if __name__ == "__main__":
    main()
