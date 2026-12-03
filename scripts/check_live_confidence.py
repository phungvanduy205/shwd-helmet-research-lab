"""Record real API outputs; regression examples are not independent test metrics."""
import hashlib
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "docs/model-quality/food-caps-20261022/regression-original.png"
OUT = ROOT / "docs/reports/confidence-runtime-20261029.json"


def main():
    report = {"purpose": "Known regression, not independent generalization metrics",
              "image": str(IMAGE.relative_to(ROOT)),
              "imageSha256": hashlib.sha256(IMAGE.read_bytes()).hexdigest(), "results": []}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=180, trust_env=False) as client:
        for model in ("yolov8", "yolo11"):
            for confidence in (.05, .35, .70):
                result = {"model": model, "confidence": confidence, "pipeline": "robust"}
                try:
                    response = client.post("/api/predict", params=result,
                                           files={"file": (IMAGE.name, IMAGE.read_bytes(), "image/png")})
                    result.update(status=response.status_code, response=response.json())
                    if response.status_code == 200:
                        data = result["response"]
                        result["thresholdRespected"] = all(
                            d["confidence"] >= confidence for d in data["detections"])
                        result["countsConsistent"] = data["counts"] == {
                            "hat": sum(d["classId"] == 0 for d in data["detections"]),
                            "person": sum(d["classId"] == 1 for d in data["detections"])}
                except Exception as exc:
                    result["error"] = repr(exc)
                report["results"].append(result)
                OUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
                print(model, confidence, result.get("status"),
                      result.get("response", {}).get("counts"), flush=True)


if __name__ == "__main__":
    main()
